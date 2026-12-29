#include "HeliotisFrameConversion.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using heliotis::Frame;
using heliotis::FramePart;
using heliotis::FramePartKind;
using Reason = heliotis::HeliotisRangeRejection::Reason;

// One source and one region, so every resource forms one cohort.
constexpr const char* kResourceGroup = "0:0";
constexpr std::size_t kIntMax = static_cast<std::size_t>((std::numeric_limits<int>::max)());

[[nodiscard]] GraphicsFormatIdentity mono8Identity()
{
    return GraphicsFormatIdentity{GraphicsFormatAuthority::Pfnc, 0x01080001U, std::nullopt, {}};
}

[[nodiscard]] std::string resourceId(const char* kind, const std::size_t partIndex)
{
    return std::string(kind) + "." + kResourceGroup + "." + std::to_string(partIndex);
}

[[nodiscard]] std::optional<std::size_t> findPartIndex(const Frame& frame, const FramePartKind kind) noexcept
{
    const auto it = std::find_if(frame.parts.cbegin(), frame.parts.cend(),
                                 [kind](const auto& part) { return part.kind == kind; });
    if (it == frame.parts.cend()) return std::nullopt;
    return static_cast<std::size_t>(std::distance(frame.parts.cbegin(), it));
}

[[nodiscard]] std::size_t elementSize(const FramePart& part) noexcept
{
    return std::visit([](const auto& values) {
        return sizeof(typename std::decay_t<decltype(values)>::value_type);
    }, part.samples);
}

[[nodiscard]] bool holdsUint16(const FramePart& part) noexcept
{
    return std::holds_alternative<std::vector<std::uint16_t>>(part.samples);
}

[[nodiscard]] bool holdsBytes(const FramePart& part) noexcept
{
    return std::holds_alternative<std::vector<std::uint8_t>>(part.samples);
}

[[nodiscard]] bool holdsDouble(const FramePart& part) noexcept
{
    return std::holds_alternative<std::vector<double>>(part.samples);
}

[[nodiscard]] GraphicsSampleByteOrder hostByteOrder() noexcept
{
    const std::uint16_t one = 1U;
    return *reinterpret_cast<const std::uint8_t*>(&one) == 1U
        ? GraphicsSampleByteOrder::LittleEndian : GraphicsSampleByteOrder::BigEndian;
}

/** How one part fits onto a GraphicsEngine grid; missing samples stay invalid. */
struct Fit {
    int width = 0;
    int height = 0;
    std::size_t expected = 0;
    std::size_t available = 0;
    bool oneRow = false;
};

[[nodiscard]] std::optional<Fit> fitPart(const FramePart& part) noexcept
{
    const std::size_t count = part.sampleCount();
    if (count == 0U) return std::nullopt;
    Fit fit;
    const bool declared = part.width != 0U && part.height != 0U && part.width <= kIntMax
        && part.height <= kIntMax
        && static_cast<std::uint64_t>(part.width) * part.height <= kIntMax;
    if (declared) {
        fit.width = static_cast<int>(part.width);
        fit.height = static_cast<int>(part.height);
        fit.expected = static_cast<std::size_t>(part.width) * part.height;
    } else {
        fit.oneRow = true;
        fit.width = static_cast<int>((std::min)(count, kIntMax));
        fit.height = 1;
        fit.expected = static_cast<std::size_t>(fit.width);
    }
    fit.available = (std::min)(count, fit.expected);
    return fit;
}

/** Fixed-capacity deviation recorder; recording never allocates past the record. */
struct AnomalyContext {
    heliotis::HeliotisFrameAnomalies* list = nullptr;
    std::size_t partCount = 0;
    std::uint64_t sequence = 0;
    std::array<std::uint64_t, heliotis::HeliotisFrameAnomalies::reasonCount> noted{};

    void note(const Reason reason, const std::size_t partIndex, const int width, const int height,
              const std::uint64_t readableBytes, const std::uint64_t requiredBytes) noexcept
    {
        if (!list) return;
        const auto slot = static_cast<std::size_t>(reason);
        if (slot >= noted.size()) return;
        if (partIndex < 64U) {
            const std::uint64_t bit = std::uint64_t{1} << partIndex;
            if ((noted[slot] & bit) != 0U) return;
            noted[slot] |= bit;
        }
        heliotis::HeliotisRangeRejection evidence;
        evidence.reason = reason;
        evidence.partCount = static_cast<std::uint32_t>(partCount);
        evidence.affectedPart = static_cast<std::uint32_t>(partIndex);
        evidence.width = width > 0 ? static_cast<std::uint32_t>(width) : 0U;
        evidence.height = height > 0 ? static_cast<std::uint32_t>(height) : 0U;
        evidence.frameSequence = sequence;
        evidence.readableBytes = readableBytes;
        evidence.requiredBytes = requiredBytes;
        list->add(evidence);
    }

    void noteFit(const FramePart& part, const std::size_t partIndex, const Fit& fit) noexcept
    {
        const std::uint64_t size = elementSize(part);
        const std::uint64_t readable = part.sampleBytes();
        const std::uint64_t required = static_cast<std::uint64_t>(fit.expected) * size;
        if (fit.oneRow) {
            note(Reason::InvalidDimensions, partIndex, fit.width, fit.height, readable, required);
        } else if (part.sampleCount() < fit.expected) {
            note(Reason::TruncatedData, partIndex, fit.width, fit.height, readable, required);
        } else if (part.sampleCount() > fit.expected) {
            note(Reason::InvalidLayout, partIndex, fit.width, fit.height, readable, required);
        }
    }
};

[[nodiscard]] std::uint8_t graphicsBitDepth(const FramePart& part) noexcept
{
    return part.bitsPerSample == 0
        ? std::uint8_t{0}
        : static_cast<std::uint8_t>((std::min)(std::uint16_t{part.bitsPerSample}, std::uint16_t{255U}));
}

[[nodiscard]] std::string lowerCase(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](const unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return value;
}

[[nodiscard]] MeasurementFieldDescriptor fieldDescriptor(const FramePart& part, const char* fallbackName,
                                                         const MeasurementValueDomain domain)
{
    const std::string displayName = part.name.empty() ? std::string(fallbackName) : part.name;
    return {std::string("heliotis.") + lowerCase(displayName), displayName, "", domain,
            MeasurementSampleKind::GridSample, graphicsBitDepth(part)};
}

[[nodiscard]] std::optional<GraphicsLengthUnit> distanceUnit(const std::string& value) noexcept
{
    const std::string unit = lowerCase(value);
    if (unit == "nm") return GraphicsLengthUnit::Nanometer;
    if (unit == "um") return GraphicsLengthUnit::Micrometer;
    if (unit == "mm") return GraphicsLengthUnit::Millimeter;
    return std::nullopt;
}

[[nodiscard]] bool isRectifiedOutput(const std::string& outputMode) noexcept
{
    return lowerCase(outputMode) == "rectifiedc";
}

[[nodiscard]] bool hasUsableScan3dGeometry(const heliotis::Scan3dGeometry& geometry) noexcept
{
    if (!distanceUnit(geometry.distanceUnit).has_value() || !std::isfinite(geometry.zScale)
        || !std::isfinite(geometry.zOffset)) {
        return false;
    }
    return !isRectifiedOutput(geometry.outputMode)
        || (std::isfinite(geometry.xScale) && std::isfinite(geometry.yScale)
            && std::isfinite(geometry.xOffset) && std::isfinite(geometry.yOffset));
}

[[nodiscard]] double finiteSampleScale(const FramePart& part) noexcept
{
    return std::isfinite(part.sampleScale) ? part.sampleScale : 1.0;
}

[[nodiscard]] GraphicsChannelRole channelRoleFor(const FramePartKind kind) noexcept
{
    switch (kind) {
    case FramePartKind::Intensity: return GraphicsChannelRole::Intensity;
    case FramePartKind::Confidence: return GraphicsChannelRole::Confidence;
    case FramePartKind::Range:
    case FramePartKind::Unknown: break;
    }
    return GraphicsChannelRole::CoordinateC;
}

[[nodiscard]] std::string imageName(const FramePart& part);

template <typename Resource>
void stampCapture(Resource& resource, const Frame& frame, const heliotis::DeviceIdentity& camera);

/** One retained C4 source component and the handle that resources use to refer to it. */
struct RetainedSource {
    std::string id;
    std::optional<GraphicsFrameBuilder::SourceComponent> component;
};

[[nodiscard]] std::optional<GraphicsFrameBuilder::SourceComponent> addComponent(
    GraphicsFrameBuilder& builder, const std::string& id, const GraphicsSampleComponentLayout& layout,
    const FramePart& part, const Frame& frame, const heliotis::DeviceIdentity& camera,
    const std::string& displayName)
{
    GraphicsSamplePartSource delivered;
    delivered.data = std::visit([](const auto& payload) -> const void* { return payload.data(); },
                                part.samples);
    delivered.bytes = static_cast<std::size_t>(part.sampleBytes());
    auto source = builder.addSourceComponent(id, layout, &delivered, 1U, displayName, kResourceGroup);
    stampCapture(source, frame, camera);
    return source;
}

/** Retain one delivered C4 part as one source component with the reported vendor identity. */
[[nodiscard]] RetainedSource retainC4Source(GraphicsFrameBuilder& builder, const Frame& frame,
                                            const std::size_t partIndex,
                                            const heliotis::DeviceIdentity& camera)
{
    RetainedSource retained;
    retained.id = resourceId("source", partIndex);
    const FramePart& part = frame.parts[partIndex];
    if (part.sampleCount() == 0U) return retained;

    const auto fit = fitPart(part);
    GraphicsSampleComponentLayout layout;
    if (part.reportedPixelFormatCode) {
        // The C API reports a signed 64-bit value. Retain its full bit pattern.
        // With no report the optional format stays absent, including when a
        // vendor label happened to resemble a standard PFNC name.
        layout.format = GraphicsFormatIdentity{GraphicsFormatAuthority::Vendor,
            static_cast<std::uint64_t>(*part.reportedPixelFormatCode),
            std::nullopt, "Heliotis.C4Hdl"};
    }
    layout.reportedFormatName = part.pixelFormat;

    GraphicsSamplePartLayout sample;
    sample.reportedFormatName = part.pixelFormat;
    const std::uint8_t wordBits = holdsBytes(part) ? std::uint8_t{8U}
        : holdsUint16(part) ? std::uint8_t{16U} : std::uint8_t{64U};
    const GraphicsSampleType sampleType = holdsDouble(part)
        ? GraphicsSampleType::Float : GraphicsSampleType::Unsigned;
    const GraphicsSampleByteOrder nativeOrder = hostByteOrder();
    const int width = fit ? fit->width : 1;
    const int height = fit ? fit->height : 1;
    sample.kind = GraphicsSampleStorageKind::Raster;
    sample.extent = GraphicsSampleExtent{static_cast<std::uint64_t>(width),
                                         static_cast<std::uint64_t>(height)};
    sample.raster = GraphicsRasterLayout{GraphicsSampleRowBoundary::LinePadded,
        static_cast<std::uint64_t>(width) * wordBits};
    sample.byteOrder = nativeOrder;
    sample.bitOrder = GraphicsSampleBitOrder::LeastSignificantFirst;
    layout.extent = sample.extent;

    GraphicsChannel channel;
    channel.role = channelRoleFor(part.kind);
    channel.type = sampleType;
    channel.bits = wordBits;
    GraphicsSamplePosition position;
    position.part = 0U;
    position.firstBit = 0U;
    position.groupStepBits = wordBits;
    position.groupColumns = 1U;
    position.rowStepBits = static_cast<std::int64_t>(width) * wordBits;
    position.wordBits = wordBits;
    position.byteOrder = nativeOrder;
    position.bitOrder = GraphicsSampleBitOrder::LeastSignificantFirst;
    channel.position = std::move(position);
    layout.channels.push_back(std::move(channel));
    if (!part.reportedDimensions.empty() && part.reportedDimensions[0] > 0)
        sample.source.reportedWidth = static_cast<std::uint64_t>(part.reportedDimensions[0]);
    if (part.reportedDimensions.size() > 1U && part.reportedDimensions[1] > 0)
        sample.source.reportedHeight = static_cast<std::uint64_t>(part.reportedDimensions[1]);
    layout.parts.push_back(std::move(sample));

    retained.component = addComponent(builder, retained.id, layout, part, frame, camera,
                                      imageName(part) + " (C4Hdl source)");
    auto& attributes = retained.component->capture().attributes;
    if (part.reportedPartIndex) attributes.setInteger("C4Hdl.PartIndex", *part.reportedPartIndex);
    if (part.reportedGetter == heliotis::FramePartGetter::Uint16)
        attributes.setText("C4Hdl.Getter", "C4Buf_getDataPartUint16");
    else if (part.reportedGetter == heliotis::FramePartGetter::Float64)
        attributes.setText("C4Hdl.Getter", "C4Buf_getDataPartFloat");
    attributes.setText("C4Hdl.HostSampleStorage", holdsBytes(part) ? "ByteSpan" :
        (holdsUint16(part) ? "UInt16" : "Float64"));
    if (std::isfinite(part.sampleScale))
        attributes.setReal("C4Hdl.EffectiveSampleScale", part.sampleScale);
    if (!part.name.empty()) attributes.setText("ChunkPartType", part.name);
    if (!part.reportedDimensions.empty()) {
        std::string dimensions;
        for (const auto dimension : part.reportedDimensions) {
            if (!dimensions.empty()) dimensions += ',';
            dimensions += std::to_string(dimension);
        }
        attributes.setText("C4Hdl.ReportedDimensions", dimensions);
    }
    return retained;
}

/** A second declaration of received bytes as Mono8, without changing them. */
[[nodiscard]] RetainedSource addMono8Declaration(GraphicsFrameBuilder& builder, const Frame& frame,
                                                 const std::size_t partIndex, const int width,
                                                 const int height, const heliotis::DeviceIdentity& camera)
{
    RetainedSource derived;
    derived.id = resourceId("source", partIndex) + ".mono8";
    const FramePart& part = frame.parts[partIndex];
    GraphicsSampleComponentLayout layout;
    layout.standardLayoutFormat = mono8Identity();
    layout.reportedFormatName = "Mono8";
    layout.extent = GraphicsSampleExtent{static_cast<std::uint64_t>(width),
                                         static_cast<std::uint64_t>(height)};
    GraphicsSamplePartLayout sample;
    sample.reportedFormatName = "Mono8";
    sample.kind = GraphicsSampleStorageKind::Raster;
    sample.extent = layout.extent;
    sample.raster = GraphicsRasterLayout{GraphicsSampleRowBoundary::LinePadded,
        static_cast<std::uint64_t>(width) * 8U};
    sample.byteOrder = GraphicsSampleByteOrder::NotApplicable;
    layout.parts.push_back(std::move(sample));
    derived.component = addComponent(builder, derived.id, layout, part, frame, camera,
                                     imageName(part) + " (raw Mono8)");
    return derived;
}

[[nodiscard]] std::string imageName(const FramePart& part)
{
    if (!part.name.empty()) return part.name;
    switch (part.kind) {
    case FramePartKind::Intensity: return "Intensity";
    case FramePartKind::Confidence: return "Confidence";
    case FramePartKind::Range: return "Range";
    case FramePartKind::Unknown: break;
    }
    return "Raw Part";
}

/** Device-reported facts of this capture, on every resource. */
template <typename Resource>
void stampCapture(Resource& resource, const Frame& frame, const heliotis::DeviceIdentity& camera)
{
    GraphicsCaptureInfo& capture = resource.capture();
    capture.camera.vendor = camera.vendor;
    capture.camera.model = camera.model;
    capture.camera.serialNumber = camera.serialNumber;
    if (frame.timestampNs) {
        capture.time.ticks = *frame.timestampNs;
        capture.time.ticksPerSecond = 1000000000ULL;
        capture.time.clock = GraphicsClock::Device;
        capture.attributes.setInteger("ChunkTimestamp",
                                      static_cast<std::int64_t>(*frame.timestampNs));
    }
    if (frame.nativeFrameId
        && *frame.nativeFrameId <= static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)())) {
        capture.attributes.setInteger("ChunkFrameID", static_cast<std::int64_t>(*frame.nativeFrameId));
    }
}

/** One image part planned for the builder; typed parts refer to their source, unknown formats get a raw preview. */
struct ImagePlan {
    std::size_t partIndex = 0;
    int width = 0;
    int height = 0;
    std::uint8_t significantBits = 0;
    bool rawMono8 = false;
};

[[nodiscard]] std::optional<ImagePlan> planPartImage(const FramePart& part, const std::size_t partIndex,
                                                     AnomalyContext& anomalies)
{
    const auto fit = fitPart(part);
    if (!fit) {
        anomalies.note(Reason::MissingData, partIndex,
                       static_cast<int>((std::min)(std::size_t{part.width}, kIntMax)),
                       static_cast<int>((std::min)(std::size_t{part.height}, kIntMax)), 0U, 0U);
        return std::nullopt;
    }
    anomalies.noteFit(part, partIndex, *fit);

    ImagePlan plan;
    plan.partIndex = partIndex;
    plan.width = fit->width;
    plan.height = fit->height;
    if (holdsUint16(part)) {
        if (static_cast<std::size_t>(fit->width) > kIntMax / 2U) {
            anomalies.note(Reason::SizeLimitExceeded, partIndex, fit->width, fit->height,
                           part.sampleBytes(), static_cast<std::uint64_t>(fit->expected) * 2U);
            return std::nullopt;
        }
        const std::uint8_t bits = part.bitsPerSample == 0
            ? std::uint8_t{16}
            : (std::min)(part.bitsPerSample, std::uint8_t{16});
        plan.significantBits = bits < 16U ? bits : std::uint8_t{0};
        return plan;
    }

    const std::size_t size = elementSize(part);
    if (static_cast<std::size_t>(fit->width) > kIntMax / size) {
        anomalies.note(Reason::SizeLimitExceeded, partIndex, fit->width, fit->height,
                       part.sampleBytes(), static_cast<std::uint64_t>(fit->expected) * size);
        return std::nullopt;
    }
    plan.rawMono8 = true;
    plan.width = fit->width * static_cast<int>(size);
    plan.height = fit->height;
    plan.significantBits = 0U;
    if (size != sizeof(std::uint8_t)) {
        // Floating samples have no integer image format: derive a raw Mono8 preview.
        anomalies.note(Reason::UnsupportedFormat, partIndex, fit->width, fit->height,
                       part.sampleBytes(), static_cast<std::uint64_t>(fit->expected) * size);
    }
    return plan;
}

/** Planned range: attached part ordinals and every non-sample field. */
struct PlannedRange {
    std::size_t partIndex = 0;
    int width = 0;
    int height = 0;
    std::optional<std::size_t> intensityIndex;
    std::optional<std::size_t> confidenceIndex;
    Fit rangeFit;
    bool rawPartPreview = false;
    double zScale = 1.0;
    double zOffset = 0.0;
    GraphicsLengthUnit lengthUnit = GraphicsLengthUnit::Unspecified;
    RangeFrameXYCoordinateMode xyCoordinateMode = RangeFrameXYCoordinateMode::PixelGrid;
    double xScale = 1.0;
    double yScale = 1.0;
    double xOffset = 0.0;
    double yOffset = 0.0;
    const char* sensorType = "Heliotis H8 (raw range)";
    MeasurementFieldDescriptor rangeField;
};

[[nodiscard]] std::optional<std::size_t> attachChannel(const Frame& frame, const FramePartKind kind,
                                                       const PlannedRange& grid, AnomalyContext& anomalies)
{
    const auto index = findPartIndex(frame, kind);
    if (!index) return std::nullopt;
    const FramePart& part = frame.parts[*index];
    const auto fit = fitPart(part);
    if (!fit) return std::nullopt;
    if (part.width != static_cast<std::uint32_t>(grid.width)
        || part.height != static_cast<std::uint32_t>(grid.height)) {
        anomalies.note(Reason::InvalidLayout, *index, grid.width, grid.height, part.sampleBytes(),
                       static_cast<std::uint64_t>(grid.rangeFit.expected) * elementSize(part));
        return std::nullopt;
    }
    anomalies.noteFit(part, *index, *fit);
    return index;
}

[[nodiscard]] std::optional<PlannedRange> planRange(const Frame& frame, AnomalyContext& anomalies)
{
    const std::optional<std::size_t> typedRangeIndex = findPartIndex(frame, FramePartKind::Range);
    std::optional<std::size_t> rangeIndex;
    bool rawPartPreview = true;
    if (typedRangeIndex && frame.parts[*typedRangeIndex].sampleCount() != 0U) {
        rangeIndex = typedRangeIndex;
        rawPartPreview = frame.scan3dGeometry.has_value() && !hasUsableScan3dGeometry(*frame.scan3dGeometry);
    }
    if (!rangeIndex) {
        for (std::size_t index = 0; index < frame.parts.size(); ++index) {
            if (frame.parts[index].sampleCount() != 0U) {
                rangeIndex = index;
                break;
            }
        }
    }
    if (!rangeIndex) return std::nullopt;
    if (rangeIndex != typedRangeIndex) rawPartPreview = true;
    const FramePart& rangePart = frame.parts[*rangeIndex];

    const Fit rangeFit = *fitPart(rangePart);
    anomalies.noteFit(rangePart, *rangeIndex, rangeFit);
    rawPartPreview = rawPartPreview || rangeFit.oneRow;

    PlannedRange planned;
    planned.rangeFit = rangeFit;
    planned.partIndex = *rangeIndex;
    planned.width = rangeFit.width;
    planned.height = rangeFit.height;
    planned.rawPartPreview = rawPartPreview;
    planned.intensityIndex = attachChannel(frame, FramePartKind::Intensity, planned, anomalies);
    planned.confidenceIndex = attachChannel(frame, FramePartKind::Confidence, planned, anomalies);

    const bool hasCalibratedZ = !rawPartPreview && frame.scan3dGeometry.has_value();
    planned.rangeField = fieldDescriptor(rangePart, rawPartPreview ? "Raw Part" : "Range",
                                         hasCalibratedZ ? MeasurementValueDomain::Calibrated
                                                        : MeasurementValueDomain::Native);
    planned.zScale = finiteSampleScale(rangePart);
    planned.zOffset = 0.0;
    // Without calibrated X/Y the grid keeps its pixels; do not invent a pitch.
    planned.xyCoordinateMode = RangeFrameXYCoordinateMode::PixelGrid;
    if (hasCalibratedZ) {
        const heliotis::Scan3dGeometry& geometry = *frame.scan3dGeometry;
        planned.lengthUnit = *distanceUnit(geometry.distanceUnit);
        planned.zScale *= geometry.zScale;
        planned.zOffset = geometry.zOffset;
        if (isRectifiedOutput(geometry.outputMode)) {
            planned.xyCoordinateMode = RangeFrameXYCoordinateMode::UniformPhysical;
            planned.xScale = geometry.xScale;
            planned.yScale = geometry.yScale;
            planned.xOffset = geometry.xOffset;
            planned.yOffset = geometry.yOffset;
        }
    }
    planned.sensorType = rawPartPreview
        ? "Heliotis H8 (raw part preview)"
        : (frame.scan3dGeometry
               ? (planned.xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                      ? "Heliotis H8 (CalibratedC pixel grid)"
                      : "Heliotis H8")
               : "Heliotis H8 (raw range)");
    return planned;
}

void referenceC4Source(GraphicsResourceDescriptor& descriptor,
                       const std::optional<std::string>& sourceId)
{
    if (!sourceId) return;
    const auto found = std::find_if(descriptor.derivedFromSources.begin(),
                                   descriptor.derivedFromSources.end(),
                                   [&](const GraphicsSourceReference& reference) {
                                       return reference.sourceComponentId == *sourceId;
                                   });
    if (found == descriptor.derivedFromSources.end())
        descriptor.derivedFromSources.push_back({*sourceId, 0U});
}

} // namespace

namespace heliotis {

const char* frameFitWarning(const HeliotisRangeRejection::Reason reason) noexcept
{
    switch (reason) {
    case HeliotisRangeRejection::Reason::None:
        return nullptr;
    case HeliotisRangeRejection::Reason::MissingRange:
        return "The frame carried no usable range part.";
    case HeliotisRangeRejection::Reason::MissingData:
        return "A frame part carried no data and was omitted.";
    case HeliotisRangeRejection::Reason::InvalidDimensions:
        return "Frame dimensions were unusable; the delivered samples were published as one row.";
    case HeliotisRangeRejection::Reason::UnsupportedFormat:
        return "A frame part had no matching image format; its bytes were published as raw Mono8.";
    case HeliotisRangeRejection::Reason::InvalidLayout:
        return "Frame data did not match the declared layout; it was fitted to the declared shape.";
    case HeliotisRangeRejection::Reason::StrideBelowMinimum:
        return "Frame data stride was below the minimum; the data was fitted to the declared shape.";
    case HeliotisRangeRejection::Reason::TruncatedData:
        return "Frame data was shorter than the declared size; the missing points are zero and, "
               "in the range data, marked invalid.";
    case HeliotisRangeRejection::Reason::MissingCalibration:
    case HeliotisRangeRejection::Reason::InvalidCalibration:
    case HeliotisRangeRejection::Reason::UnsupportedGeometry:
    case HeliotisRangeRejection::Reason::UnsupportedUnit:
        return "Frame calibration was unusable; the range was published in its native domain.";
    case HeliotisRangeRejection::Reason::SizeLimitExceeded:
        return "A frame part exceeded the size limit and was omitted.";
    case HeliotisRangeRejection::Reason::StorageRefused:
        return "Frame storage was refused.";
    }
    return "Frame calibration was unusable; the range was published in its native domain.";
}

FrameConversion convertFrame(const Frame& frame, GraphicsFrameBuilder& builder, const DeviceIdentity& camera)
{
    FrameConversion outcome;
    outcome.anomalies = frame.anomalies;
    for (std::size_t index = 0; index < outcome.anomalies.count; ++index) {
        outcome.anomalies.entries[index].frameSequence = frame.sequence;
    }
    if (frame.parts.empty()) {
        outcome.frame = GraphicsFrameError::InvalidInput;
        return outcome;
    }

    AnomalyContext anomalies;
    anomalies.list = &outcome.anomalies;
    anomalies.partCount = frame.parts.size();
    anomalies.sequence = frame.sequence;

    // Plan first: a floating intensity part attached to the grid stays a channel.
    const std::optional<PlannedRange> rangePlan = planRange(frame, anomalies);
    std::vector<ImagePlan> imagePlans;
    for (std::size_t partIndex = 0; partIndex < frame.parts.size(); ++partIndex) {
        const FramePart& part = frame.parts[partIndex];
        bool imagePart = false;
        switch (part.kind) {
        case FramePartKind::Intensity:
            imagePart = !(rangePlan && rangePlan->intensityIndex == partIndex && !holdsUint16(part));
            break;
        case FramePartKind::Confidence:
            imagePart = !(rangePlan && rangePlan->confidenceIndex == partIndex);
            break;
        case FramePartKind::Range:
            imagePart = part.sampleCount() != 0U && !(rangePlan && rangePlan->partIndex == partIndex);
            break;
        case FramePartKind::Unknown:
            imagePart = !(rangePlan && rangePlan->partIndex == partIndex);
            break;
        }
        if (!imagePart) continue;
        if (auto plan = planPartImage(part, partIndex, anomalies)) imagePlans.push_back(*plan);
    }
    if (!rangePlan && imagePlans.empty()) {
        outcome.frame = GraphicsFrameError::InvalidInput;
        return outcome;
    }

    builder.metadata().frameId = frame.frameId;
    builder.metadata().frameIndex = frame.nativeFrameId;

    std::vector<std::optional<std::string>> sourceIds;
    std::vector<std::optional<GraphicsFrameBuilder::SourceComponent>> sourceHandles;
    sourceIds.reserve(frame.parts.size());
    sourceHandles.reserve(frame.parts.size());
    for (std::size_t i = 0; i < frame.parts.size(); ++i) {
        RetainedSource retained = retainC4Source(builder, frame, i, camera);
        if (retained.component) {
            sourceIds.push_back(retained.id);
            sourceHandles.push_back(*retained.component);
        } else {
            sourceIds.push_back(std::nullopt);
            sourceHandles.push_back(std::nullopt);
        }
    }

    std::vector<std::optional<RetainedSource>> mono8Declarations(frame.parts.size());
    const auto mono8Id = [&](const std::size_t partIndex, const int width, const int height) -> std::string {
        if (!mono8Declarations[partIndex]) {
            mono8Declarations[partIndex] = addMono8Declaration(builder, frame, partIndex, width, height, camera);
        }
        return mono8Declarations[partIndex]->id;
    };

    std::vector<GraphicsFrameBuilder::Image> images;
    images.reserve(imagePlans.size());
    std::size_t imageOrdinal = 0;
    for (const ImagePlan& plan : imagePlans) {
        const FramePart& part = frame.parts[plan.partIndex];
        std::string name = imageName(part);
        std::size_t duplicates = 0;
        for (const ImagePlan& other : imagePlans) {
            if (imageName(frame.parts[other.partIndex]) == name) ++duplicates;
        }
        if (duplicates > 1) name += " " + std::to_string(imageOrdinal + 1);
        ++imageOrdinal;
        if (!plan.rawMono8) {
            auto image = builder.addImage(resourceId("image", plan.partIndex),
                                          *sourceHandles[plan.partIndex], name, kResourceGroup);
            image->significantBits = plan.significantBits;
            stampCapture(image, frame, camera);
            referenceC4Source(image.descriptor(), sourceIds[plan.partIndex]);
            images.push_back(image);
        } else {
            (void)mono8Id(plan.partIndex, plan.width, plan.height);
            auto image = builder.addImage(resourceId("image", plan.partIndex),
                                          *mono8Declarations[plan.partIndex]->component, name, kResourceGroup);
            stampCapture(image, frame, camera);
            referenceC4Source(image.descriptor(), sourceIds[plan.partIndex]);
            images.push_back(image);
        }
    }

    if (rangePlan) {
        const std::string rangeChannelId = *sourceIds[rangePlan->partIndex];
        auto range = builder.addRange(resourceId("range", rangePlan->partIndex), rangePlan->width,
                                      rangePlan->height, "Range", kResourceGroup);
        RangeFrame& fields = *range;
        fields.lengthUnit = rangePlan->lengthUnit;
        fields.z.samples = {rangeChannelId, 0U};
        fields.z.scale = rangePlan->zScale;
        fields.z.offset = rangePlan->zOffset;
        fields.xyCoordinateMode = rangePlan->xyCoordinateMode;
        fields.xScale = rangePlan->xScale;
        fields.yScale = rangePlan->yScale;
        fields.xOffset = rangePlan->xOffset;
        fields.yOffset = rangePlan->yOffset;
        fields.rangeField = rangePlan->rangeField;
        fields.sensorType = rangePlan->sensorType;
        fields.frameId = frame.frameId;
        if (rangePlan->intensityIndex) {
            const FramePart& intensityPart = frame.parts[*rangePlan->intensityIndex];
            const std::string intensityChannelId = *sourceIds[*rangePlan->intensityIndex];
            fields.intensity.samples = {intensityChannelId, 0U};
            fields.intensity.scale = finiteSampleScale(intensityPart);
            fields.intensity.offset = 0.0;
            fields.intensityField = fieldDescriptor(intensityPart, "Intensity", MeasurementValueDomain::Native);
        }
        if (rangePlan->confidenceIndex) {
            const FramePart& confidencePart = frame.parts[*rangePlan->confidenceIndex];
            const std::string confidenceChannelId = *sourceIds[*rangePlan->confidenceIndex];
            fields.confidence.samples = {confidenceChannelId, 0U};
            fields.confidence.scale = finiteSampleScale(confidencePart);
            fields.confidence.offset = 0.0;
            fields.confidenceField = fieldDescriptor(confidencePart, "Confidence", MeasurementValueDomain::Native);
        }
        stampCapture(range, frame, camera);
        referenceC4Source(range.descriptor(), sourceIds[rangePlan->partIndex]);
        if (rangePlan->intensityIndex)
            referenceC4Source(range.descriptor(), sourceIds[*rangePlan->intensityIndex]);
        if (rangePlan->confidenceIndex)
            referenceC4Source(range.descriptor(), sourceIds[*rangePlan->confidenceIndex]);
    }

    outcome.frame = builder.publish();
    return outcome;
}

} // namespace heliotis
