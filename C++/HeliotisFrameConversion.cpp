#include "HeliotisFrameConversion.h"
#include "Internal/HeliotisPartFit.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using heliotis::Frame;
using heliotis::FramePart;
using heliotis::FramePartKind;
using heliotis::partfit::isUsableScale;
using Reason = heliotis::HeliotisRangeRejection::Reason;

// One source and one region, so every resource forms one cohort.
constexpr const char* kResourceGroup = "0:0";
constexpr std::size_t kIntMax = static_cast<std::size_t>((std::numeric_limits<int>::max)());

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

/** Bytes of the samples that a part declares, and how many of them arrived. */
struct Delivery {
    std::uint64_t received = 0;
    std::uint64_t expected = 0;

    void add(const FramePart& part) noexcept
    {
        const auto fit = fitPart(part);
        if (!fit) return;
        received += static_cast<std::uint64_t>(fit->available) * elementSize(part);
        expected += static_cast<std::uint64_t>(fit->expected) * elementSize(part);
    }

    /** Sets the attributes that the Plugin SDK defines for an incomplete frame, unless everything arrived. */
    void mark(GraphicsCaptureInfo& capture) const
    {
        if (received >= expected) return;
        capture.attributes.setBoolean("incomplete", true);
        capture.attributes.setInteger("receivedBytes", static_cast<std::int64_t>(received), "B");
        capture.attributes.setInteger("expectedBytes", static_cast<std::int64_t>(expected), "B");
    }
};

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
    if (!distanceUnit(geometry.distanceUnit).has_value() || !isUsableScale(geometry.zScale)
        || !std::isfinite(geometry.zOffset)) {
        return false;
    }
    return !isRectifiedOutput(geometry.outputMode)
        || (isUsableScale(geometry.xScale) && isUsableScale(geometry.yScale)
            && std::isfinite(geometry.xOffset) && std::isfinite(geometry.yOffset));
}

/** The scale of the stored codes, or 1 if the device gave none that can be used. */
[[nodiscard]] double usableSampleScale(const FramePart& part) noexcept
{
    return isUsableScale(part.sampleScale) ? part.sampleScale : 1.0;
}

[[nodiscard]] GraphicsChannelRole channelRoleFor(const FramePartKind kind) noexcept
{
    switch (kind) {
    case FramePartKind::Intensity: return GraphicsChannelRole::Intensity;
    case FramePartKind::Confidence: return GraphicsChannelRole::Confidence;
    case FramePartKind::Range: return GraphicsChannelRole::CoordinateC;
    case FramePartKind::Unknown: break;
    }
    return GraphicsChannelRole::Unknown;
}

[[nodiscard]] std::string imageName(const FramePart& part);

template <typename Resource>
void stampCapture(const Resource& resource, const Frame& frame, const heliotis::DeviceIdentity& camera,
                  std::initializer_list<std::optional<std::size_t>> parts);

/** Retain one delivered C4 part with samples as one source component with the reported vendor identity. */
[[nodiscard]] GraphicsFrameBuilder::SourceComponent retainC4Source(
    GraphicsFrameBuilder& builder, const Frame& frame, const std::size_t partIndex, const Fit& fit,
    const heliotis::DeviceIdentity& camera)
{
    const FramePart& part = frame.parts[partIndex];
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
    sample.kind = GraphicsSampleStorageKind::Raster;
    sample.extent = GraphicsSampleExtent{static_cast<std::uint64_t>(fit.width),
                                         static_cast<std::uint64_t>(fit.height)};
    sample.raster = GraphicsRasterLayout{GraphicsSampleRowBoundary::LinePadded,
        static_cast<std::uint64_t>(fit.width) * wordBits};
    sample.byteOrder = nativeOrder;
    sample.bitOrder = GraphicsSampleBitOrder::LeastSignificantFirst;
    layout.extent = sample.extent;

    GraphicsChannel channel;
    channel.role = channelRoleFor(part.kind);
    channel.type = sampleType;
    channel.bits = wordBits;
    GraphicsSamplePosition position;
    position.groupStepBits = wordBits;
    position.rowStepBits = static_cast<std::int64_t>(fit.width) * wordBits;
    position.wordBits = wordBits;
    position.byteOrder = nativeOrder;
    channel.position = std::move(position);
    layout.channels.push_back(std::move(channel));
    if (!part.reportedDimensions.empty() && part.reportedDimensions[0] > 0)
        sample.source.reportedWidth = static_cast<std::uint64_t>(part.reportedDimensions[0]);
    if (part.reportedDimensions.size() > 1U && part.reportedDimensions[1] > 0)
        sample.source.reportedHeight = static_cast<std::uint64_t>(part.reportedDimensions[1]);
    layout.parts.push_back(std::move(sample));

    GraphicsSamplePartSource delivered;
    delivered.data = std::visit([](const auto& payload) -> const void* { return payload.data(); }, part.samples);
    delivered.bytes = static_cast<std::size_t>(part.sampleBytes());
    const auto source = builder.addSourceComponent(resourceId("source", partIndex), layout, &delivered, 1U,
                                                   imageName(part) + " (C4Hdl source)", kResourceGroup);
    stampCapture(source, frame, camera, {partIndex});
    auto& attributes = source.capture().attributes;
    if (part.reportedPartIndex) attributes.setInteger("C4Hdl.PartIndex", *part.reportedPartIndex);
    if (part.reportedGetter == heliotis::FramePartGetter::Uint16)
        attributes.setText("C4Hdl.Getter", "C4Buf_getDataPartUint16");
    else if (part.reportedGetter == heliotis::FramePartGetter::Float64)
        attributes.setText("C4Hdl.Getter", "C4Buf_getDataPartFloat");
    attributes.setText("C4Hdl.HostSampleStorage", holdsBytes(part) ? "ByteSpan" :
        (holdsUint16(part) ? "UInt16" : "Float64"));
    if (isUsableScale(part.sampleScale))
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
    return source;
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

/** Retain captured Scan3d chunk values, not a composed per-resource calibration. */
void stampScan3dFacts(GraphicsAttributeList& attributes, const heliotis::Scan3dGeometry& geometry)
{
    if (!geometry.outputMode.empty())
        attributes.setText("C4Hdl.ChunkScan3dOutputMode", geometry.outputMode);
    if (!geometry.distanceUnit.empty())
        attributes.setText("C4Hdl.ChunkScan3dDistanceUnit", geometry.distanceUnit);

    // The captured distance-unit label above is retained verbatim, including
    // unsupported labels. Finite reported zeros are facts, not inferred pitch.
    const auto report = [&attributes](const char* name, const double value) {
        if (std::isfinite(value)) attributes.setReal(name, value);
    };
    report("C4Hdl.ChunkScan3dCoordinateC.Scale", geometry.zScale);
    report("C4Hdl.ChunkScan3dCoordinateC.Offset", geometry.zOffset);
    // readScan3dGeometry only reads A/B in RectifiedC. CalibratedC must
    // never publish the defaults or old values as newly reported axes.
    if (isRectifiedOutput(geometry.outputMode)) {
        report("C4Hdl.ChunkScan3dCoordinateA.Scale", geometry.xScale);
        report("C4Hdl.ChunkScan3dCoordinateA.Offset", geometry.xOffset);
        report("C4Hdl.ChunkScan3dCoordinateB.Scale", geometry.yScale);
        report("C4Hdl.ChunkScan3dCoordinateB.Offset", geometry.yOffset);
    }
}

/** Device-reported facts of this capture, on every resource, and what is missing of the @p parts that it shows. */
template <typename Resource>
void stampCapture(const Resource& resource, const Frame& frame, const heliotis::DeviceIdentity& camera,
                  const std::initializer_list<std::optional<std::size_t>> parts)
{
    GraphicsCaptureInfo& capture = resource.capture();
    Delivery delivery;
    // One part can be the heights and a channel of the same Range. Its bytes arrived only once.
    for (auto part = parts.begin(); part != parts.end(); ++part)
        if (*part && std::find(parts.begin(), part, *part) == part) delivery.add(frame.parts[**part]);
    delivery.mark(capture);
    capture.camera.vendor = camera.vendor;
    capture.camera.model = camera.model;
    capture.camera.serialNumber = camera.serialNumber;
    if (frame.scan3dGeometry) stampScan3dFacts(capture.attributes, *frame.scan3dGeometry);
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

/** An image of all samples of a part. */
struct ImagePlan {
    std::size_t partIndex = 0;
    std::uint8_t significantBits = 0;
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

    const std::size_t size = elementSize(part);
    if (static_cast<std::size_t>(fit->width) > kIntMax / size) {
        anomalies.note(Reason::SizeLimitExceeded, partIndex, fit->width, fit->height,
                       part.sampleBytes(), static_cast<std::uint64_t>(fit->expected) * size);
        return std::nullopt;
    }
    ImagePlan plan;
    plan.partIndex = partIndex;
    if (holdsUint16(part) && part.bitsPerSample < 16U) plan.significantBits = part.bitsPerSample;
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
        rawPartPreview = !isUsableScale(frame.parts[*rangeIndex].sampleScale)
            || (frame.scan3dGeometry.has_value() && !hasUsableScan3dGeometry(*frame.scan3dGeometry));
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
    planned.zScale = usableSampleScale(rangePart);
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
        return "The format of a frame part is unknown; its bytes are shown as they are.";
    case HeliotisRangeRejection::Reason::InvalidLayout:
        return "Frame data did not match the declared layout; it was fitted to the declared shape.";
    case HeliotisRangeRejection::Reason::StrideBelowMinimum:
        return "Frame data stride was below the minimum; the data was fitted to the declared shape.";
    case HeliotisRangeRejection::Reason::TruncatedData:
        return "Frame data was shorter than the declared size; the missing points are invalid.";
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

    std::vector<std::optional<GraphicsFrameBuilder::SourceComponent>> sources(frame.parts.size());
    for (std::size_t index = 0; index < frame.parts.size(); ++index)
        if (const auto fit = fitPart(frame.parts[index]))
            sources[index].emplace(retainC4Source(builder, frame, index, *fit, camera));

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
        const auto image = builder.addImage(resourceId("image", plan.partIndex), *sources[plan.partIndex],
                                            name, kResourceGroup);
        image->significantBits = plan.significantBits;
        stampCapture(image, frame, camera, {plan.partIndex});
    }

    if (rangePlan) {
        auto range = builder.addRange(resourceId("range", rangePlan->partIndex), rangePlan->width,
                                      rangePlan->height, "Range", kResourceGroup);
        RangeFrame& fields = *range;
        fields.lengthUnit = rangePlan->lengthUnit;
        fields.z.samples = sources[rangePlan->partIndex]->channel(0U);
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
            fields.intensity.samples = sources[*rangePlan->intensityIndex]->channel(0U);
            fields.intensity.scale = usableSampleScale(intensityPart);
            fields.intensityField = fieldDescriptor(intensityPart, "Intensity", MeasurementValueDomain::Native);
        }
        if (rangePlan->confidenceIndex) {
            const FramePart& confidencePart = frame.parts[*rangePlan->confidenceIndex];
            fields.confidence.samples = sources[*rangePlan->confidenceIndex]->channel(0U);
            fields.confidence.scale = usableSampleScale(confidencePart);
            fields.confidenceField = fieldDescriptor(confidencePart, "Confidence", MeasurementValueDomain::Native);
        }
        stampCapture(range, frame, camera,
                     {rangePlan->partIndex, rangePlan->intensityIndex, rangePlan->confidenceIndex});
    }

    outcome.frame = builder.publish();
    return outcome;
}

} // namespace heliotis
