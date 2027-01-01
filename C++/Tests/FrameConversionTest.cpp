#include "HeliotisFrameConversion.h"
#include "Internal/HeliotisPartFit.h"
#include "Internal/HeliotisScan3dGeometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <vector>

namespace {

bool check(const bool condition, const char* message)
{
    if (!condition) std::cerr << message << '\n';
    return condition;
}

[[nodiscard]] bool near(const std::optional<double> value, const double expected, const double tolerance = 1e-9)
{
    return value.has_value() && std::fabs(*value - expected) <= tolerance;
}

[[nodiscard]] bool exact(const std::optional<double> value, const double expected)
{
    return value.has_value() && *value == expected;
}

[[nodiscard]] heliotis::FrameConversion convert(const heliotis::Frame& frame)
{
    GraphicsFrameBuilder builder;
    return heliotis::convertFrame(frame, builder);
}

[[nodiscard]] const RangeFrame* rangeOf(const heliotis::FrameConversion& conversion)
{
    if (!conversion.frame) return nullptr;
    const GraphicsRangeResource* resource = conversion.frame.value().firstRange();
    return resource ? &resource->payload : nullptr;
}

[[nodiscard]] const GraphicsSampleComponentResource* sourceById(const GraphicsFrame& frame, const std::string& id)
{
    for (const auto& source : frame.sourceComponents()) {
        if (source.descriptor.id == id) return &source;
    }
    return nullptr;
}

/** Whether a resource says that @p received of @p expected bytes arrived, or without them that nothing is missing. */
template <typename Resource>
[[nodiscard]] bool isMarked(const Resource& resource, const std::int64_t received = 0, const std::int64_t expected = 0)
{
    const auto& attributes = resource.descriptor.capture.attributes;
    const auto* const mark = attributes.find("incomplete");
    const auto* const arrived = attributes.find("receivedBytes");
    const auto* const whole = attributes.find("expectedBytes");
    if (expected == 0) return !mark && !arrived && !whole;
    return mark && mark->type == GraphicsAttributeType::Boolean && mark->integer == 1 && arrived
        && arrived->integer == received && arrived->unit == "B" && whole && whole->integer == expected && whole->unit == "B";
}

[[nodiscard]] const GraphicsSampleComponentResource* sourceOfChannel(const GraphicsFrame& frame,
                                                                     const GraphicsChannelRef& reference)
{
    return sourceById(frame, reference.componentId);
}

[[nodiscard]] std::optional<double> storedAt(const GraphicsFrame& frame, const GraphicsField& field,
                                             const int column, const int row)
{
    return frame.read(field).value(column, row);
}

[[nodiscard]] std::optional<double> physicalAt(const GraphicsFrame& frame, const GraphicsField& field,
                                               const int column, const int row)
{
    return frame.read(field).physical(column, row);
}

[[nodiscard]] std::optional<double> imageStored(const GraphicsFrame& frame, const GraphicsImageResource& image,
                                                const int column, const int row)
{
    return frame.read(image.payload.channels.front()).value(column, row);
}

// The reported chunks are capture facts, never the composed Range transform.
[[nodiscard]] bool scan3dFacts(const GraphicsCaptureInfo& capture,
                               const std::optional<heliotis::Scan3dGeometry>& geometry)
{
    const auto& attrs = capture.attributes;
    const auto matchesText = [&](const char* name, const std::string& expected) {
        const auto* entry = attrs.find(name);
        return expected.empty() ? !entry : entry && entry->type == GraphicsAttributeType::Text
            && entry->text == expected;
    };
    const auto matchesReal = [&](const char* name, bool reported, double expected) {
        const auto* entry = attrs.find(name);
        return !reported || !std::isfinite(expected) ? !entry
            : entry && entry->type == GraphicsAttributeType::Real && entry->real == expected;
    };
    const heliotis::Scan3dGeometry empty;
    const auto& g = geometry ? *geometry : empty;
    const bool rectified = geometry && g.outputMode == "RectifiedC";
    return matchesText("C4Hdl.ChunkScan3dOutputMode", g.outputMode)
        && matchesText("C4Hdl.ChunkScan3dDistanceUnit", g.distanceUnit)
        && matchesReal("C4Hdl.ChunkScan3dCoordinateC.Scale", geometry.has_value(), g.zScale)
        && matchesReal("C4Hdl.ChunkScan3dCoordinateC.Offset", geometry.has_value(), g.zOffset)
        && matchesReal("C4Hdl.ChunkScan3dCoordinateA.Scale", rectified, g.xScale)
        && matchesReal("C4Hdl.ChunkScan3dCoordinateA.Offset", rectified, g.xOffset)
        && matchesReal("C4Hdl.ChunkScan3dCoordinateB.Scale", rectified, g.yScale)
        && matchesReal("C4Hdl.ChunkScan3dCoordinateB.Offset", rectified, g.yOffset);
}

[[nodiscard]] bool scan3dFactsOnAll(const GraphicsFrame& frame,
                                    const std::optional<heliotis::Scan3dGeometry>& geometry)
{
    for (const auto& source : frame.sourceComponents())
        if (!scan3dFacts(source.descriptor.capture, geometry)) return false;
    for (const auto& image : frame.images())
        if (!scan3dFacts(image.descriptor.capture, geometry)) return false;
    for (const auto& range : frame.ranges())
        if (!scan3dFacts(range.descriptor.capture, geometry)) return false;
    return true;
}

// Vendor-neutral mock uses the acquisition reader itself, not a hand-built
// geometry passed straight to the adapter. It can reject a selector separately.
[[nodiscard]] std::optional<heliotis::Scan3dGeometry> capturedGeometry(
    const heliotis::Scan3dGeometry& reported, std::string_view unavailableAxis = {})
{
    std::string_view selected;
    return heliotis::scan3d::readReportedGeometry(
        [&](std::string_view name) -> std::optional<std::string> {
            const auto& text = name == "ChunkScan3dDistanceUnit" ? reported.distanceUnit : reported.outputMode;
            return text.empty() ? std::nullopt : std::optional<std::string>(text);
        },
        [&](std::string_view axis) {
            if (axis == unavailableAxis) return false;
            selected = axis;
            return true;
        },
        [&](std::string_view name) -> std::optional<double> {
            const bool scale = name == "ChunkScan3dCoordinateScale";
            const double value = selected == "CoordinateA" ? (scale ? reported.xScale : reported.xOffset)
                : selected == "CoordinateB" ? (scale ? reported.yScale : reported.yOffset)
                : (scale ? reported.zScale : reported.zOffset);
            return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
        });
}

namespace gfd = graphics_frame_detail;

/** A borrowed allocation that keeps the test buffer alive elsewhere. */
class BorrowedAllocation final : public gfd::GraphicsAllocation
{
public:
    BorrowedAllocation(std::byte* base, const std::size_t capacity) noexcept
        : gfd::GraphicsAllocation(base, capacity, gfd::GraphicsAllocationOrigin::Borrowed, 1U,
                                  gfd::GraphicsAllocationState::Writable)
    {
    }

    void destroy() noexcept override { delete this; }
};

/** Returns one fixed slice over a test buffer, so conversion can keep samples in place. */
class FixedBufferAllocator final : public gfd::GraphicsFrameAllocator
{
public:
    FixedBufferAllocator(std::byte* data, const std::size_t bytes) noexcept
        : m_data(data), m_bytes(bytes)
    {
    }

    [[nodiscard]] GraphicsResult<gfd::GraphicsAllocationSlice> allocate(const std::size_t bytes,
                                                                        const std::size_t) noexcept override
    {
        if (!m_data || bytes > m_bytes) return GraphicsFrameError::Allocation;
        auto* allocation = new (std::nothrow) BorrowedAllocation(m_data, m_bytes);
        if (!allocation) return GraphicsFrameError::Allocation;
        gfd::GraphicsAllocationSlice slice;
        slice.backing = gfd::GraphicsAllocationRef::adoptNew(allocation);
        slice.offset = 0U;
        slice.size = bytes;
        return slice;
    }

private:
    std::byte* m_data;
    std::size_t m_bytes;
};

class FixedBufferSource final : public GraphicsFrameContextSource
{
public:
    FixedBufferSource(std::byte* data, const std::size_t bytes)
        : m_bytes(bytes)
        , m_context(std::make_shared<FixedBufferAllocator>(data, bytes))
    {
    }

    [[nodiscard]] std::size_t fixedBufferBytes() const noexcept override { return m_bytes; }

private:
    [[nodiscard]] GraphicsResult<gfd::GraphicsFrameContext> beginFrame(const std::size_t) noexcept override
    {
        return m_context;
    }

    std::size_t m_bytes;
    gfd::GraphicsFrameContext m_context;
};

using Reason = heliotis::HeliotisRangeRejection::Reason;

} // namespace

int main()
{
    heliotis::Frame frame;
    frame.sequence = 7;
    frame.frameId = "h8-7";
    frame.parts = {
        {heliotis::FramePartKind::Range, "Range", "Coord3D_ABC32f", 2, 2, 64,
         std::vector<double>{1.5, 2.5, 3.5, 4.5}},
        {heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 2, 2, 16,
         std::vector<std::uint16_t>{10U, 20U, 30U, 40U}},
    };
    frame.scan3dGeometry = heliotis::Scan3dGeometry{"RectifiedC", "um", 2.0, 3.0, 0.5, 100.0, 200.0, -10.0};
    frame.parts.at(1).sampleScale = 0.5;

    const auto scene = convert(frame);
    const RangeFrame* rangePointer = rangeOf(scene);
    if (!check(rangePointer != nullptr, "A valid H8 range part must produce a range.")) return 1;
    const GraphicsFrame& published = scene.frame.value();
    const RangeFrame& range = *rangePointer;
    if (!check(range.width == 2 && range.height == 2
                   && range.rangeField.displayName == "Range"
                   && range.intensityField.displayName == "Intensity"
                   && exact(storedAt(published, range.z, 1, 1), 4.5)
                   && near(physicalAt(published, range.z, 1, 1), 4.5 * 0.5 - 10.0)
                   && exact(storedAt(published, range.intensity, 1, 0), 20.0)
                   && near(physicalAt(published, range.intensity, 1, 0), 10.0)
                   && range.intensityField.bitsPerSample == 16U
                   && range.lengthUnit == GraphicsLengthUnit::Micrometer
                   && near(std::optional<double>(range.xScale), 2.0)
                   && near(std::optional<double>(range.yScale), 3.0)
                   && near(std::optional<double>(range.z.scale), 0.5)
                   && near(std::optional<double>(range.xOffset), 100.0)
                   && near(std::optional<double>(range.yOffset), 200.0)
                   && near(std::optional<double>(range.z.offset), -10.0)
                   && range.z.samples.componentId == "source.0:0.0"
                   && range.intensity.samples.componentId == "source.0:0.1"
                   && !range.z.validity && !range.intensity.validity
                   && range.canDerivePointCloud() && range.canDeriveSurface(),
               "The frame must preserve H8 geometry, values and calibration."))
        return 1;
    if (!check(published.ranges().size() == 1U && published.images().size() == 1U
                   && published.ranges().front().descriptor.id == "range.0:0.0"
                   && published.ranges().front().descriptor.groupId == "0:0"
                   && published.images().front().descriptor.id == "image.0:0.1"
                   && published.images().front().descriptor.groupId == "0:0"
                   && published.images().front().descriptor.displayName == "Intensity"
                   && published.images().front().descriptor.registration
                       == GraphicsImageRegistration::Unspecified
                   && published.images().front().descriptor.derivedFromSources.empty()
                   && published.images().front().payload.channels.front().componentId == "source.0:0.1",
               "One grouped range and intensity image must publish."))
        return 1;
    const auto& intensityImage = published.images().front();
    if (!check(intensityImage.payload.width == 2 && intensityImage.payload.height == 2
                   && intensityImage.payload.significantBits == 0U
                   && intensityImage.payload.channels[0].componentId == "source.0:0.1"
                   && intensityImage.payload.channels[0].channel == 0U
                   && exact(imageStored(published, intensityImage, 0, 0), 10.0)
                   && exact(imageStored(published, intensityImage, 1, 1), 40.0),
               "The intensity image must refer to the unscaled source samples."))
        return 1;

    // A non-unit stored-part scale must remain independent of the reported
    // C chunk scale. The reported zero offset remains present; A/B facts
    // are meaningful only in RectifiedC, even if a caller retains old values.
    {
        auto calibrated = frame;
        calibrated.parts[0].sampleScale = 2.0;
        calibrated.scan3dGeometry->zOffset = 0.0;
        for (const auto* mode : {"RectifiedC", "CalibratedC"}) {
            calibrated.scan3dGeometry->outputMode = mode;
            const auto conversion = convert(calibrated);
            const auto* r = rangeOf(conversion);
            const auto* source = r ? sourceOfChannel(conversion.frame.value(), r->z.samples) : nullptr;
            const auto* partScale = source
                ? source->descriptor.capture.attributes.find("C4Hdl.EffectiveSampleScale") : nullptr;
            if (!check(r && scan3dFactsOnAll(conversion.frame.value(), calibrated.scan3dGeometry)
                           && partScale && partScale->type == GraphicsAttributeType::Real
                           && partScale->real == 2.0 && r->z.scale == 1.0 && r->z.offset == 0.0
                           && exact(storedAt(conversion.frame.value(), r->z, 1, 1), 4.5)
                           && exact(physicalAt(conversion.frame.value(), r->z, 1, 1), 4.5),
                       "Preserve independent reported geometry without changing effective calibration.")) return 1;
        }
        calibrated.scan3dGeometry.reset();
        const auto absent = convert(calibrated);
        const auto* r = rangeOf(absent);
        if (!check(r && scan3dFactsOnAll(absent.frame.value(), std::nullopt)
                       && r->rangeField.domain == MeasurementValueDomain::Native
                       && r->z.scale == 2.0,
                   "Missing geometry must remain absent and preserve native fallback.")) return 1;
    }

    // One missing chunk must not discard other independently reported facts.
    {
        auto captured = frame;
        // Exercise the fallback field name, not only an explicit vendor part name.
        captured.parts[0].name.clear();
        const heliotis::Scan3dGeometry complete{"RectifiedC", "um", 2.0, 3.0, 0.5, 0.0, 200.0, 0.0};
        const double absent = std::numeric_limits<double>::quiet_NaN();
        for (int missing = 0; missing < 9; ++missing) {
            auto reported = complete;
            switch (missing) {
            case 0: reported.outputMode.clear(); break;
            case 1: reported.distanceUnit.clear(); break;
            case 2: reported.zScale = absent; break;
            case 3: reported.zOffset = absent; break;
            case 4: reported.xScale = absent; break;
            case 5: reported.xOffset = absent; break;
            case 6: reported.yScale = absent; break;
            case 7: reported.yOffset = absent; break;
            case 8: break; // Complete control.
            }
            captured.scan3dGeometry = capturedGeometry(reported);
            const auto conversion = convert(captured);
            const auto* r = rangeOf(conversion);
            if (!check(captured.scan3dGeometry && r
                           && scan3dFactsOnAll(conversion.frame.value(), reported),
                       "Independently observed Scan3d chunks survive the acquisition reader and adapter.")) return 1;
            const bool ready = missing == 8;
            if (!check(r->rangeField.domain == (ready ? MeasurementValueDomain::Calibrated
                                                      : MeasurementValueDomain::Native)
                           && r->lengthUnit == (ready ? GraphicsLengthUnit::Micrometer
                                                      : GraphicsLengthUnit::Unspecified)
                           && r->xyCoordinateMode == (ready ? RangeFrameXYCoordinateMode::UniformPhysical
                                                           : RangeFrameXYCoordinateMode::PixelGrid)
                           && r->rangeField.displayName == "Range"
                           && r->sensorType == (ready ? "Heliotis H8" : "Heliotis H8 (raw range)")
                           && exact(storedAt(conversion.frame.value(), r->z, 1, 1), 4.5),
                       "Only complete reported geometry can claim calibrated coordinates; typed Range identity is independent.")) return 1;
        }
        // Failed selector A must not read the previous C as A, nor hide B.
        captured.scan3dGeometry = capturedGeometry(complete, "CoordinateA");
        auto withoutA = complete;
        withoutA.xScale = withoutA.xOffset = absent;
        const auto rejectedAxis = convert(captured);
        if (!check(captured.scan3dGeometry && rejectedAxis.frame
                       && scan3dFactsOnAll(rejectedAxis.frame.value(), withoutA)
                       && rangeOf(rejectedAxis)->rangeField.domain == MeasurementValueDomain::Native
                       && rangeOf(rejectedAxis)->rangeField.displayName == "Range"
                       && rangeOf(rejectedAxis)->sensorType == "Heliotis H8 (raw range)",
                   "Failed axis selection must not fabricate reports or block another axis.")) return 1;
        auto scalar = complete;
        scalar.outputMode = "CalibratedC";
        captured.scan3dGeometry = capturedGeometry(scalar);
        const auto calibrated = convert(captured);
        if (!check(calibrated.frame && scan3dFactsOnAll(calibrated.frame.value(), scalar)
                       && rangeOf(calibrated)->rangeField.domain == MeasurementValueDomain::Calibrated
                       && rangeOf(calibrated)->usesPixelGridXY()
                       && rangeOf(calibrated)->rangeField.displayName == "Range"
                       && rangeOf(calibrated)->sensorType == "Heliotis H8 (CalibratedC pixel grid)",
                   "CalibratedC keeps no A/B reports and retains the pixel grid.")) return 1;
        // A reported zero scale is still a capture fact, but not a transform.
        auto zeroScale = scalar;
        zeroScale.zScale = 0.0;
        captured.scan3dGeometry = capturedGeometry(zeroScale);
        const auto invalidScale = convert(captured);
        if (!check(invalidScale.frame && scan3dFactsOnAll(invalidScale.frame.value(), zeroScale)
                       && rangeOf(invalidScale)->rangeField.domain == MeasurementValueDomain::Native
                       && rangeOf(invalidScale)->rangeField.displayName == "Range"
                       && rangeOf(invalidScale)->sensorType == "Heliotis H8 (raw range)",
                   "A genuinely reported zero scale remains present without claiming calibration.")) return 1;
        auto unknownMode = scalar;
        unknownMode.outputMode = "VendorMode";
        captured.scan3dGeometry = capturedGeometry(unknownMode);
        const auto unsupportedMode = convert(captured);
        if (!check(unsupportedMode.frame && scan3dFactsOnAll(unsupportedMode.frame.value(), unknownMode)
                       && rangeOf(unsupportedMode)->rangeField.domain == MeasurementValueDomain::Native
                       && rangeOf(unsupportedMode)->rangeField.displayName == "Range"
                       && rangeOf(unsupportedMode)->sensorType == "Heliotis H8 (raw range)",
                   "A reported unsupported mode remains raw, not a calibrated C map.")) return 1;
        captured.scan3dGeometry = capturedGeometry(heliotis::Scan3dGeometry{});
        const auto unreported = convert(captured);
        if (!check(!captured.scan3dGeometry && unreported.frame
                       && scan3dFactsOnAll(unreported.frame.value(), std::nullopt)
                       && rangeOf(unreported)->rangeField.displayName == "Range"
                       && rangeOf(unreported)->sensorType == "Heliotis H8 (raw range)",
                   "A capture with no reported facts remains absent.")) return 1;
    }

    // The C4Hdl typed getter exposes host samples, not confirmed original
    // transport packing. A numeric value resembling PFNC is still a vendor
    // report; a missing report is distinct from a reported zero.
    {
        auto reported = frame;
        auto& height = reported.parts[0];
        height.reportedPixelFormatCode = 0;
        height.reportedPartIndex = 2;
        height.reportedDimensions = {2, 2};
        height.reportedGetter = heliotis::FramePartGetter::Float64;
        auto& intensity = reported.parts[1];
        intensity.pixelFormat = "Mono12";
        intensity.bitsPerSample = 12;
        intensity.reportedPixelFormatCode = 0x01100005;
        intensity.reportedPartIndex = 4;
        intensity.reportedDimensions = {2, 2};
        intensity.reportedGetter = heliotis::FramePartGetter::Uint16;
        reported.parts.push_back({heliotis::FramePartKind::Confidence, "Confidence", "", 2, 2, 64,
                                  std::vector<double>{0.25, 0.5, 0.75, 1.0}});
        reported.parts.back().reportedGetter = heliotis::FramePartGetter::Float64;
        reported.parts.back().reportedPartIndex = 5;
        reported.parts.back().reportedDimensions = {2, 2};
        reported.parts.push_back({heliotis::FramePartKind::Unknown, "Vendor Extra", "Vendor Extra", 3, 1, 8,
                                  std::vector<std::uint8_t>{0x10, 0x20, 0x30}});
        constexpr std::uint64_t wideCode = 0x100000001ULL;
        reported.parts.back().reportedPixelFormatCode = static_cast<std::int64_t>(wideCode);
        reported.parts.back().reportedPartIndex = 6;
        reported.parts.back().reportedDimensions = {3, 1};
        reported.parts.back().reportedGetter = heliotis::FramePartGetter::Uint16;
        const auto converted = convert(reported);
        if (!check(static_cast<bool>(converted.frame), "Source-bearing C4 frame must publish.")) return 1;
        const auto& result = converted.frame.value();
        const auto sources = result.sourceComponents();
        if (!check(sources.size() >= 4U && result.ranges().size() == 1U && result.images().size() == 2U,
                   "Retain one source part per delivered part alongside interpreted resources.")) return 1;

        for (std::size_t i = 0; i < reported.parts.size(); ++i) {
            const auto& part = reported.parts[i];
            const auto& source = sources[i];
            const auto& layout = source.payload.layout;
            const auto& sample = layout.parts.at(0);
            const auto& bytes = source.payload.partBytes.at(0);
            const auto* expected = std::visit([](const auto& data) -> const void* { return data.data(); },
                                               part.samples);
            const auto* ordinal = source.descriptor.capture.attributes.find("C4Hdl.PartIndex");
            const auto* dimensions = source.descriptor.capture.attributes.find("C4Hdl.ReportedDimensions");
            if (!check(layout.format.has_value() == part.reportedPixelFormatCode.has_value()
                           && !layout.standardLayoutFormat && !sample.standardLayoutFormat
                           && layout.reportedFormatName == part.pixelFormat
                           && !sample.source.partId
                           && sample.source.reportedWidth == static_cast<std::uint64_t>(part.reportedDimensions[0])
                           && sample.source.reportedHeight == static_cast<std::uint64_t>(part.reportedDimensions[1])
                           && bytes.size() == part.sampleBytes()
                           && std::memcmp(bytes.data(), expected, bytes.size()) == 0
                           && ordinal && ordinal->integer == *part.reportedPartIndex
                           && dimensions && dimensions->text == (i == 3 ? "3,1" : "2,2"),
                       "Retain exact C4Hdl getter bytes and report without converting them.")) return 1;
            if (layout.format
                && !check(layout.format->authority == GraphicsFormatAuthority::Vendor
                              && layout.format->vendorAuthority == "Heliotis.C4Hdl"
                              && layout.format->code == static_cast<std::uint64_t>(*part.reportedPixelFormatCode)
                              && !layout.format->namespaceCode,
                          "Retain vendor identity without labelling it PFNC.")) return 1;
            const auto& channel = layout.channels.at(0);
            const auto& position = channel.position.value();
            const bool unsigned16 = i == 1U;
            const bool unsigned8 = i == 3U;
            const unsigned expectedWidth = i == 3U ? 3U : 2U;
            const unsigned expectedHeight = i == 3U ? 1U : 2U;
            const GraphicsChannelRole expectedRole = i == 0U ? GraphicsChannelRole::CoordinateC
                : i == 1U ? GraphicsChannelRole::Intensity
                : i == 2U ? GraphicsChannelRole::Confidence : GraphicsChannelRole::Unknown;
            if (!check(layout.channels.size() == 1U
                           && channel.type == (unsigned16 || unsigned8 ? GraphicsSampleType::Unsigned
                                                                       : GraphicsSampleType::Float)
                           && channel.bits == (unsigned8 ? 8U : unsigned16 ? 16U : 64U)
                           && channel.role == expectedRole
                           && position.part == 0U && position.firstBit == 0U
                           && position.groupColumns == 1U
                           && position.groupStepBits == (unsigned8 ? 8U : unsigned16 ? 16U : 64U)
                           && position.rowStepBits
                               == static_cast<std::int64_t>(expectedWidth
                                   * (unsigned8 ? 8U : unsigned16 ? 16U : 64U))
                           && position.wordBits == (unsigned8 ? 8U : unsigned16 ? 16U : 64U)
                           && sample.kind == GraphicsSampleStorageKind::Raster
                           && layout.extent && layout.extent->width == expectedWidth
                           && layout.extent->height == expectedHeight
                           && sample.raster && sample.raster->rowStrideBits
                               == static_cast<std::uint64_t>(expectedWidth)
                                   * (unsigned8 ? 8U : unsigned16 ? 16U : 64U),
                       "Typed C4 parts declare their exact channel and layout.")) return 1;
        }
        const auto& interpreted = result.ranges().front();
        const auto& image = result.images().front();
        const auto& extraPreview = result.images()[1];
        const auto* extraSource = sourceOfChannel(result, extraPreview.payload.channels.front());
        if (!check(sources[0].payload.layout.format->code == 0
                       && !sources[2].payload.layout.format
                       && sources[3].payload.layout.format->code == wideCode
                       && interpreted.payload.z.samples.componentId == sources[0].descriptor.id
                       && image.payload.channels.front().componentId == sources[1].descriptor.id
                       && image.payload.significantBits == 12U
                       && exact(imageStored(result, image, 0, 0), 10.0)
                       && exact(storedAt(result, interpreted.payload.z, 1, 1), 4.5)
                       && exact(storedAt(result, interpreted.payload.intensity, 1, 0), 20.0)
                       && extraPreview.payload.width == 3 && extraPreview.payload.height == 1
                       && extraSource == &sources[3]
                       && !extraSource->payload.layout.standardLayoutFormat
                       && extraPreview.descriptor.derivedFromSources.empty(),
                   "Every image and field refers to the samples of its own C4 part.")) return 1;
    }

    frame.parts.at(1).bitsPerSample = 12;
    const auto twelveBit = convert(frame);
    if (!check(twelveBit.frame && twelveBit.frame.value().images().size() == 1U
                   && twelveBit.frame.value().images().front().payload.significantBits == 12U
                   && exact(imageStored(twelveBit.frame.value(), twelveBit.frame.value().images().front(), 1, 0),
                            20.0),
               "A 12-bit intensity part must declare its bits in 16-bit samples.")) {
        return 1;
    }

    frame.parts.at(1).bitsPerSample = 8;
    frame.parts.at(1).samples = std::vector<std::uint16_t>{10U, 300U, 30U, 40U};
    const auto eightBit = convert(frame);
    if (!check(eightBit.frame && eightBit.frame.value().images().size() == 1U
                   && eightBit.frame.value().images().front().payload.significantBits == 8U
                   && exact(imageStored(eightBit.frame.value(), eightBit.frame.value().images().front(), 1, 0),
                            300.0)
                   && exact(imageStored(eightBit.frame.value(), eightBit.frame.value().images().front(), 0, 0),
                            10.0),
               "An 8-bit intensity part must keep its exact stored values and significant bits.")) {
        return 1;
    }

    frame.parts.at(1).samples = std::vector<std::uint16_t>{10U, 300U, 30U};
    const auto shortPart = convert(frame);
    if (!check(shortPart.frame && shortPart.frame.value().ranges().size() == 1U
                   && shortPart.frame.value().images().size() == 1U
                   && shortPart.frame.value().images().front().payload.width == 2
                   && shortPart.frame.value().images().front().payload.height == 2
                   && !imageStored(shortPart.frame.value(), shortPart.frame.value().images().front(), 1, 1)
                   && exact(imageStored(shortPart.frame.value(), shortPart.frame.value().images().front(), 0, 0),
                            10.0)
                   && !physicalAt(shortPart.frame.value(), shortPart.frame.value().ranges().front().payload.intensity,
                                  1, 1),
               "A short part must publish at its declared shape without a zero-filled tail.")) {
        return 1;
    }

    auto malformed = frame;
    malformed.parts.at(1).width = 0;
    const auto oneRow = convert(malformed);
    if (!check(oneRow.frame && oneRow.frame.value().images().size() == 1U
                   && oneRow.frame.value().images().front().payload.width == 3
                   && oneRow.frame.value().images().front().payload.height == 1
                   && exact(imageStored(oneRow.frame.value(), oneRow.frame.value().images().front(), 1, 0), 300.0)
                   && exact(imageStored(oneRow.frame.value(), oneRow.frame.value().images().front(), 2, 0), 30.0),
               "A part without a declared shape must publish as one row.")) {
        return 1;
    }
    frame.parts.at(1).bitsPerSample = 16;
    frame.parts.at(1).samples = std::vector<std::uint16_t>{10U, 20U, 30U, 40U};

    auto twoImages = frame;
    twoImages.parts.push_back(twoImages.parts.at(1));
    const auto pairedImages = convert(twoImages);
    if (!check(pairedImages.frame && pairedImages.frame.value().images().size() == 2U
                   && pairedImages.frame.value().images()[0].descriptor.displayName == "Intensity 1"
                   && pairedImages.frame.value().images()[1].descriptor.displayName == "Intensity 2"
                   && pairedImages.frame.value().images()[1].descriptor.id == "image.0:0.2",
               "Repeated intensity names must stay distinguishable.")) {
        return 1;
    }

    auto floatingIntensity = frame;
    floatingIntensity.parts.at(1).samples = std::vector<double>{1.0, 2.0, 3.0, 4.0};
    const auto floatingScene = convert(floatingIntensity);
    if (!check(floatingScene.frame && floatingScene.frame.value().images().empty()
                   && exact(storedAt(floatingScene.frame.value(),
                                     floatingScene.frame.value().ranges().front().payload.intensity, 1, 0), 2.0)
                   && near(physicalAt(floatingScene.frame.value(),
                                      floatingScene.frame.value().ranges().front().payload.intensity, 1, 0),
                           1.0),
               "Floating intensity remains a range channel without an image.")) {
        return 1;
    }

    frame.scan3dGeometry->outputMode = "CalibratedC";
    const auto calibratedScene = convert(frame);
    const RangeFrame* calibratedRange = rangeOf(calibratedScene);
    if (!check(calibratedRange != nullptr
                   && calibratedRange->rangeField.domain == MeasurementValueDomain::Calibrated
                   && calibratedRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                   && !calibratedRange->hasPhysicalXY()
                   && !calibratedRange->canDerivePointCloud()
                   && calibratedRange->canDeriveSurface(),
               "CalibratedC must keep pixel-grid X/Y without a stored pitch.")) {
        return 1;
    }

    frame.scan3dGeometry.reset();
    const auto rawScene = convert(frame);
    const RangeFrame* rawRange = rangeOf(rawScene);
    if (!check(rawRange != nullptr && rawRange->rangeField.domain == MeasurementValueDomain::Native
                   && rawRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                   && rawRange->canDeriveSurface() && !rawRange->canDerivePointCloud()
                   && rawRange->sensorType == "Heliotis H8 (raw range)",
               "Range data without Scan3d geometry must stay a native pixel-grid height map.")) {
        return 1;
    }

    frame.scan3dGeometry = heliotis::Scan3dGeometry{"RectifiedC", "unsupported-unit", 2.0, 3.0, 0.5,
                                                    100.0, 200.0, -10.0};
    const auto invalidScene = convert(frame);
    const RangeFrame* invalidRange = rangeOf(invalidScene);
    if (!check(invalidRange != nullptr
                   && invalidRange->rangeField.domain == MeasurementValueDomain::Native
                   && invalidRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                   && invalidRange->canDeriveSurface()
                   && scan3dFactsOnAll(invalidScene.frame.value(), frame.scan3dGeometry),
               "Unsupported reported units must remain raw capture facts while geometry falls back.")) {
        return 1;
    }

    heliotis::Frame rawFrame;
    rawFrame.sequence = 8;
    rawFrame.parts = {{heliotis::FramePartKind::Unknown, {}, "Mono16", 2, 2, 16,
                       std::vector<std::uint16_t>{11U, 22U, 33U, 44U}}};
    const auto rawPreview = convert(rawFrame);
    const RangeFrame* rawPreviewRange = rangeOf(rawPreview);
    if (!check(rawPreviewRange != nullptr
                   && rawPreviewRange->rangeField.displayName == "Raw Part"
                   && rawPreviewRange->sensorType == "Heliotis H8 (raw part preview)"
                   && rawPreviewRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                   && rawPreviewRange->canDeriveSurface()
                   && near(physicalAt(rawPreview.frame.value(), rawPreviewRange->z, 0, 1), 33.0),
               "A valid unclassified part must still produce a raw preview.")) {
        return 1;
    }

    rawFrame.parts.push_back({heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 0, 0, 16,
                              std::vector<std::uint16_t>{}});
    if (!check(!rawFrame.isValid() && convert(rawFrame).frame,
               "An invalid auxiliary part must not hide a valid displayable part.")) {
        return 1;
    }

    {
        heliotis::Frame full;
        full.sequence = 9;
        full.frameId = "h8-9";
        full.nativeFrameId = 42U;
        full.timestampNs = 123456789ULL;
        const double nan = (std::numeric_limits<double>::quiet_NaN)();
        full.parts = {
            {heliotis::FramePartKind::Range, "Range", "Coord3D_ABC32f", 2, 2, 64,
             std::vector<double>{1.5, nan, 3.5, 4.5}},
            {heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 2, 2, 16,
             std::vector<double>{5.0, nan, 15.0, 20.0}},
            {heliotis::FramePartKind::Confidence, "Confidence", "Confidence32f", 2, 2, 32,
             std::vector<std::uint16_t>{1U, 2U, 3U, 4U}},
        };
        full.scan3dGeometry = heliotis::Scan3dGeometry{"RectifiedC", "um", 2.0, 3.0, 0.5, 100.0, 200.0, -10.0};
        const auto converted = convert(full);
        const RangeFrame* convertedRange = rangeOf(converted);
        GraphicsFrameBuilder builder;
        const auto named = heliotis::convertFrame(full, builder, {"Heliotis", "H8", "SN-1234"});
        if (!check(named.frame && named.frame.value().ranges().size() == 1U, "the named frame must publish")) return 1;
        const GraphicsCamera& camera = named.frame.value().ranges().front().descriptor.capture.camera;
        if (!check(camera.vendor == "Heliotis" && camera.model == "H8" && camera.serialNumber == "SN-1234",
                   "the capture information must name the camera")) {
            return 1;
        }
        const GraphicsFrame& convertedFrame = converted.frame.value();
        const auto* chunkId = convertedFrame.ranges().front().descriptor.capture.attributes.find("ChunkFrameID");
        const auto* chunkTime =
            convertedFrame.ranges().front().descriptor.capture.attributes.find("ChunkTimestamp");
        if (!check(converted.frame && convertedRange != nullptr && convertedFrame.ranges().size() == 1U
                       && convertedFrame.images().empty()
                       && convertedFrame.ranges().front().descriptor.id == "range.0:0.0"
                       && convertedFrame.ranges().front().descriptor.displayName == "Range"
                       && convertedFrame.ranges().front().descriptor.groupId == "0:0"
                       && convertedFrame.metadata().frameId == "h8-9"
                       && convertedFrame.metadata().frameIndex == std::uint64_t{42}
                       && convertedFrame.metadata().cohortId.empty()
                       && convertedRange->width == 2 && convertedRange->height == 2
                       && convertedRange->lengthUnit == GraphicsLengthUnit::Micrometer
                       && convertedRange->xyCoordinateMode == RangeFrameXYCoordinateMode::UniformPhysical
                       && near(std::optional<double>(convertedRange->xScale), 2.0)
                       && near(std::optional<double>(convertedRange->yScale), 3.0)
                       && near(std::optional<double>(convertedRange->z.scale), 0.5)
                       && near(std::optional<double>(convertedRange->xOffset), 100.0)
                       && near(std::optional<double>(convertedRange->yOffset), 200.0)
                       && near(std::optional<double>(convertedRange->z.offset), -10.0)
                       && convertedRange->sensorType == "Heliotis H8"
                       && convertedRange->frameId == "h8-9"
                       && convertedRange->rangeField.id == "heliotis.range"
                       && convertedRange->rangeField.displayName == "Range"
                       && convertedRange->rangeField.unitSymbol.empty()
                       && convertedRange->rangeField.domain == MeasurementValueDomain::Calibrated
                       && convertedRange->rangeField.sampleKind == MeasurementSampleKind::GridSample
                       && convertedRange->rangeField.bitsPerSample == 64U
                       && convertedRange->intensityField.id == "heliotis.intensity"
                       && convertedRange->intensityField.displayName == "Intensity"
                       && convertedRange->intensityField.domain == MeasurementValueDomain::Native
                       && convertedRange->confidenceField.id == "heliotis.confidence"
                       && convertedRange->confidenceField.bitsPerSample == 32U
                       && exact(storedAt(convertedFrame, convertedRange->z, 0, 0), 1.5)
                       && near(physicalAt(convertedFrame, convertedRange->z, 0, 0), 1.5 * 0.5 - 10.0)
                       && !physicalAt(convertedFrame, convertedRange->z, 1, 0)
                       && exact(storedAt(convertedFrame, convertedRange->z, 1, 1), 4.5)
                       && exact(storedAt(convertedFrame, convertedRange->intensity, 0, 0), 5.0)
                       && near(physicalAt(convertedFrame, convertedRange->intensity, 0, 0), 5.0)
                       && !physicalAt(convertedFrame, convertedRange->intensity, 1, 0)
                       && exact(storedAt(convertedFrame, convertedRange->confidence, 1, 1), 4.0)
                       && near(physicalAt(convertedFrame, convertedRange->confidence, 1, 1), 4.0)
                       && !convertedRange->z.validity && !convertedRange->intensity.validity
                       && !convertedRange->confidence.validity
                       && convertedFrame.ranges().front().descriptor.capture.time.ticks == 123456789ULL
                       && convertedFrame.ranges().front().descriptor.capture.time.ticksPerSecond
                           == 1000000000ULL
                       && convertedFrame.ranges().front().descriptor.capture.time.clock
                           == GraphicsClock::Device
                       && chunkId != nullptr && chunkId->integer == 42
                       && chunkTime != nullptr && chunkTime->integer == 123456789,
                   "Every converted field and chunk fact must survive.")) {
            return 1;
        }
    }

    {
        heliotis::Frame raw;
        raw.sequence = 10;
        raw.frameId = "h8-10";
        raw.parts = {
            {heliotis::FramePartKind::Range, "Range", "Mono16", 2, 2, 16,
             std::vector<std::uint16_t>{2U, 4U, 6U, 8U}},
            {heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 2, 2, 16,
             std::vector<std::uint16_t>{10U, 20U, 30U, 40U}},
            {heliotis::FramePartKind::Confidence, "Confidence", "Mono16", 2, 2, 16,
             std::vector<std::uint16_t>{1U, 2U, 3U, 4U}},
        };
        raw.parts.at(0).sampleScale = 0.5;
        raw.parts.at(1).sampleScale = 0.5;
        const auto converted = convert(raw);
        const RangeFrame* convertedRange = rangeOf(converted);
        if (!check(converted.frame && convertedRange != nullptr
                       && converted.frame.value().ranges().size() == 1U
                       && converted.frame.value().images().size() == 1U
                       && convertedRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                       && exact(storedAt(converted.frame.value(), convertedRange->z, 0, 0), 2.0)
                       && exact(storedAt(converted.frame.value(), convertedRange->z, 1, 1), 8.0)
                       && near(physicalAt(converted.frame.value(), convertedRange->z, 0, 0), 1.0)
                       && exact(storedAt(converted.frame.value(), convertedRange->intensity, 0, 0), 10.0)
                       && near(physicalAt(converted.frame.value(), convertedRange->intensity, 1, 0), 10.0)
                       && exact(storedAt(converted.frame.value(), convertedRange->confidence, 1, 1), 4.0)
                       && !convertedRange->z.validity && !convertedRange->intensity.validity
                       && !convertedRange->confidence.validity,
                   "Integer channels must preserve their exact stored sensor codes.")) {
            return 1;
        }
    }

    heliotis::Frame input;
    input.sequence = 11;
    input.frameId = "h8-11";
    input.parts = {
        {heliotis::FramePartKind::Range, "Range", "Coord3D_ABC32f", 2, 2, 64,
         std::vector<double>{1.5, 2.5, 3.5, 4.5}},
        {heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 2, 2, 16,
         std::vector<std::uint16_t>{10U, 20U, 30U, 40U}},
    };
    input.scan3dGeometry = heliotis::Scan3dGeometry{"RectifiedC", "um", 2.0, 3.0, 0.5, 100.0, 200.0, -10.0};

    // A scale of 0 would turn all heights into one value. It is no calibration, so the codes are shown.
    for (const int scale : {0, 1, 2, 3}) {
        auto zeroScale = input;
        auto& geometry = *zeroScale.scan3dGeometry;
        (scale == 0 ? zeroScale.parts.front().sampleScale
             : scale == 1 ? geometry.xScale : scale == 2 ? geometry.yScale : geometry.zScale) = 0.0;
        zeroScale.parts.at(1).sampleScale = 0.0;
        const auto unscaled = convert(zeroScale);
        const RangeFrame* unscaledRange = rangeOf(unscaled);
        if (!check(unscaledRange != nullptr
                       && unscaledRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                       && unscaledRange->lengthUnit == GraphicsLengthUnit::Unspecified
                       && unscaledRange->rangeField.domain == MeasurementValueDomain::Native
                       && unscaledRange->rangeField.displayName == "Range"
                       && unscaledRange->sensorType == (scale == 0 ? "Heliotis H8 (raw part preview)"
                                                                  : "Heliotis H8 (raw range)")
                       && exact(physicalAt(unscaled.frame.value(), unscaledRange->z, 1, 0), 2.5)
                       && exact(physicalAt(unscaled.frame.value(), unscaledRange->intensity, 1, 0), 20.0),
                   "A scale of zero must leave the codes without a calibration.")) {
            return 1;
        }
    }

    // Without a scale, the Range part still gives the heights, also behind another part.
    for (const double reported : {0.0, std::numeric_limits<double>::quiet_NaN()}) {
        heliotis::Frame intensityFirst;
        intensityFirst.parts = {
            {heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 2, 1, 16, std::vector<std::uint16_t>{10U, 20U}},
            {heliotis::FramePartKind::Range, "Range", "Mono16", 2, 1, 16, std::vector<std::uint16_t>{3U, 4U}},
        };
        for (auto& part : intensityFirst.parts) part.sampleScale = heliotis::partfit::sampleScale(reported);
        intensityFirst.scan3dGeometry = input.scan3dGeometry;
        const auto ordered = convert(intensityFirst);
        const RangeFrame* orderedRange = rangeOf(ordered);
        if (!check(orderedRange != nullptr && ordered.frame.value().ranges().size() == 1U
                       && orderedRange->xyCoordinateMode == RangeFrameXYCoordinateMode::PixelGrid
                       && orderedRange->lengthUnit == GraphicsLengthUnit::Unspecified
                       && orderedRange->rangeField.domain == MeasurementValueDomain::Native
                       && exact(physicalAt(ordered.frame.value(), orderedRange->z, 0, 0), 3.0)
                       && exact(physicalAt(ordered.frame.value(), orderedRange->z, 1, 0), 4.0)
                       && exact(physicalAt(ordered.frame.value(), orderedRange->intensity, 1, 0), 20.0),
                   "A Range part without a scale must keep its role.")) {
            return 1;
        }
    }

    auto shortRange = input;
    std::get<std::vector<double>>(shortRange.parts.front().samples).pop_back();
    const auto shortResult = convert(shortRange);
    const RangeFrame* shortRangeFrame = rangeOf(shortResult);
    if (!check(shortResult.frame && shortResult.frame.value().hasImage()
                   && shortResult.frame.value().hasRangeFrame()
                   && shortResult.frame.value().ranges().front().descriptor.id == "range.0:0.0"
                   && shortRangeFrame != nullptr
                   && exact(storedAt(shortResult.frame.value(), shortRangeFrame->z, 0, 1), 3.5)
                   && !storedAt(shortResult.frame.value(), shortRangeFrame->z, 1, 1)
                   && !physicalAt(shortResult.frame.value(), shortRangeFrame->z, 1, 1),
               "A short typed range must publish at its declared size with a missing tail.")
        // Every delivered sample is finite; only the missing point is invalid.
        || !check(!shortRangeFrame->z.validity && !shortRangeFrame->intensity.validity
                      && exact(storedAt(shortResult.frame.value(), shortRangeFrame->intensity, 0, 0), 10.0),
                  "A missing range point must be invalid without a mask, and a complete channel stays valid.")
        || !check(shortResult.anomalies.count == 1U && shortResult.anomalies.overflow == 0U
                      && shortResult.anomalies.entries[0].reason == Reason::TruncatedData
                      && shortResult.anomalies.entries[0].affectedPart == 0U
                      && shortResult.anomalies.entries[0].readableBytes == 24U
                      && shortResult.anomalies.entries[0].requiredBytes == 32U,
                  "Anomaly evidence must compare byte counts for the same part.")) {
        return 1;
    }

    const GraphicsFrame& shortFrame = shortResult.frame.value();
    if (!check(isMarked(*sourceById(shortFrame, "source.0:0.0"), 24, 32) && isMarked(*sourceById(shortFrame, "source.0:0.1"))
                   && isMarked(shortFrame.images().front()) && isMarked(shortFrame.ranges().front(), 32, 40),
               "A short range part must mark its source and the Range, but not a complete image.")) {
        return 1;
    }
    const auto complete = convert(input);
    if (!check(isMarked(complete.frame.value().ranges().front()) && isMarked(complete.frame.value().images().front())
                   && isMarked(*sourceById(complete.frame.value(), "source.0:0.0")),
               "A complete frame must have no mark.")) {
        return 1;
    }

    auto auxiliaryFailure = input;
    auxiliaryFailure.parts.push_back({heliotis::FramePartKind::Confidence, "Confidence", "Mono16", 2, 2, 16,
                                      std::vector<std::uint16_t>{1U, 2U, 3U}});
    const auto retained = convert(auxiliaryFailure);
    const RangeFrame* retainedRange = rangeOf(retained);
    if (!check(retained.anomalies.count == 1U
                   && retained.anomalies.entries[0].reason == Reason::TruncatedData
                   && retained.anomalies.entries[0].affectedPart == 2U
                   && retained.anomalies.entries[0].readableBytes == 6U
                   && retained.anomalies.entries[0].requiredBytes == 8U
                   && retained.anomalies.entries[0].partCount == 3U
                   && retained.anomalies.entries[0].width == 2U
                   && retained.anomalies.entries[0].height == 2U
                   && retained.anomalies.entries[0].frameSequence == 11U,
               "Anomaly evidence must carry the fixed part ordinal and frame sequence.")
        || !check(retained.frame && retained.frame.value().ranges().size() == 1U
                      && retained.frame.value().images().size() == 1U && retainedRange != nullptr
                      && exact(storedAt(retained.frame.value(), retainedRange->confidence, 0, 1), 3.0)
                      && exact(storedAt(retained.frame.value(), retainedRange->z, 0, 0), 1.5),
                  "A short auxiliary channel must publish its missing tail as invalid with every other part.")
        || !check(isMarked(*sourceById(retained.frame.value(), "source.0:0.2"), 6, 8)
                      && isMarked(*sourceById(retained.frame.value(), "source.0:0.0"))
                      && isMarked(retained.frame.value().ranges().front(), 46, 48)
                      && isMarked(retained.frame.value().images().front()),
                  "A short confidence part must mark its source and the Range that shows it.")
        || !check(!retainedRange->confidence.validity && !retainedRange->z.validity
                      && !storedAt(retained.frame.value(), retainedRange->confidence, 1, 1)
                      && !physicalAt(retained.frame.value(), retainedRange->confidence, 1, 1),
                  "A missing confidence point must be invalid without a mask.")) {
        return 1;
    }

    heliotis::Frame base;
    base.sequence = 21;
    base.parts = {
        {heliotis::FramePartKind::Range, "Range", "Mono16", 2, 2, 16,
         std::vector<std::uint16_t>{2U, 4U, 6U, 8U}},
        {heliotis::FramePartKind::Intensity, "Intensity", "Mono16", 2, 2, 16,
         std::vector<std::uint16_t>{10U, 20U, 30U, 40U}},
    };

    {
        // Without heights the Range shows the intensity, once as its Z and once as its channel.
        auto intensityOnly = base;
        intensityOnly.parts.erase(intensityOnly.parts.begin());
        std::get<std::vector<std::uint16_t>>(intensityOnly.parts.front().samples).resize(3);
        const auto shown = convert(intensityOnly);
        const auto& result = shown.frame.value();
        if (!check(result.ranges().size() == 1U && result.images().size() == 1U
                       && sourceOfChannel(result, result.ranges().front().payload.z.samples)
                           == sourceOfChannel(result, result.ranges().front().payload.intensity.samples),
                   "A frame with only an intensity part must show it as Z and as intensity of the Range.")
            || !check(isMarked(result.sourceComponents().front(), 6, 8) && isMarked(result.images().front(), 6, 8)
                          && isMarked(result.ranges().front(), 6, 8),
                      "A part that a Range uses twice must count once.")) {
            return 1;
        }
    }

    {
        auto shortImageInput = base;
        std::get<std::vector<std::uint16_t>>(shortImageInput.parts.at(1).samples).resize(3);
        const auto shortImage = convert(shortImageInput);
        const auto& result = shortImage.frame.value();
        if (!check(shortImage.frame && result.images().size() == 1U
                       && result.images().front().payload.width == 2
                       && result.images().front().payload.height == 2
                       && exact(imageStored(result, result.images().front(), 0, 1), 30.0)
                       && !imageStored(result, result.images().front(), 1, 1),
                   "A short Mono16 image must publish at its declared size with missing samples.")
            || !check(isMarked(result.images().front(), 6, 8) && isMarked(*sourceById(result, "source.0:0.1"), 6, 8)
                          && isMarked(*sourceById(result, "source.0:0.0")) && isMarked(result.ranges().front(), 14, 16),
                      "A short intensity part must mark its image and the Range that shows it.")
            || !check(shortImage.anomalies.count == 1U
                          && shortImage.anomalies.entries[0].reason == Reason::TruncatedData
                          && shortImage.anomalies.entries[0].affectedPart == 1U
                          && shortImage.anomalies.entries[0].readableBytes == 6U
                          && shortImage.anomalies.entries[0].requiredBytes == 8U,
                      "A short image part must be counted as TruncatedData.")) {
            return 1;
        }
    }

    {
        auto excessInput = base;
        std::get<std::vector<std::uint16_t>>(excessInput.parts.at(0).samples) =
            std::vector<std::uint16_t>{2U, 4U, 6U, 8U, 99U, 98U};
        const auto excess = convert(excessInput);
        const RangeFrame* excessRange = rangeOf(excess);
        const auto& result = excess.frame.value();
        const auto* rangeSource = sourceById(result, "source.0:0.0");
        if (!check(excessRange != nullptr && excessRange->width == 2 && excessRange->height == 2
                       && exact(storedAt(result, excessRange->z, 1, 1), 8.0)
                       && !storedAt(result, excessRange->z, 0, 2)
                       && rangeSource != nullptr && rangeSource->payload.partBytes.at(0).size() == 12U
                       && rangeSource->payload.partBytes.at(0).data()[8] == 99U
                       && rangeSource->payload.partBytes.at(0).data()[10] == 98U,
                   "A range with extra samples must publish at its declared shape and keep extra bytes.")
            || !check(isMarked(result.ranges().front()) && isMarked(*rangeSource), "Extra samples are not missing.")
            || !check(excess.anomalies.count == 1U
                          && excess.anomalies.entries[0].reason == Reason::InvalidLayout
                          && excess.anomalies.entries[0].readableBytes == 12U
                          && excess.anomalies.entries[0].requiredBytes == 8U,
                      "Extra samples must be counted as InvalidLayout.")) {
            return 1;
        }
    }

    {
        auto shortRangeInput = base;
        std::get<std::vector<std::uint16_t>>(shortRangeInput.parts.at(0).samples).resize(2);
        shortRangeInput.parts.at(0).sampleScale = 0.5;
        const auto shortConverted = convert(shortRangeInput);
        const RangeFrame* shortConvertedRange = rangeOf(shortConverted);
        const auto& result = shortConverted.frame.value();
        if (!check(shortConvertedRange != nullptr
                       && exact(storedAt(result, shortConvertedRange->z, 1, 0), 4.0)
                       && near(physicalAt(result, shortConvertedRange->z, 1, 0), 2.0)
                       && !storedAt(result, shortConvertedRange->z, 0, 1)
                       && !storedAt(result, shortConvertedRange->z, 1, 1)
                       && physicalAt(result, shortConvertedRange->z, 0, 1) == std::nullopt
                       && result.images().size() == 1U,
                   "A short integer range must leave missing samples invalid without zero-filling.")
            || !check(!shortConvertedRange->z.validity
                          && shortConverted.anomalies.count == 1U
                          && shortConverted.anomalies.entries[0].reason == Reason::TruncatedData
                          && shortConverted.anomalies.entries[0].affectedPart == 0U
                          && shortConverted.anomalies.entries[0].readableBytes == 4U
                          && shortConverted.anomalies.entries[0].requiredBytes == 8U,
                      "The short range must be counted and need no mask.")) {
            return 1;
        }
    }

    {
        auto shortIntensityInput = base;
        std::get<std::vector<std::uint16_t>>(shortIntensityInput.parts.at(1).samples).resize(1);
        const auto shortIntensity = convert(shortIntensityInput);
        const RangeFrame* shortIntensityRange = rangeOf(shortIntensity);
        const auto& result = shortIntensity.frame.value();
        if (!check(shortIntensityRange != nullptr
                       && exact(storedAt(result, shortIntensityRange->intensity, 0, 0), 10.0)
                       && !storedAt(result, shortIntensityRange->intensity, 1, 0)
                       && !storedAt(result, shortIntensityRange->intensity, 0, 1)
                       && !storedAt(result, shortIntensityRange->intensity, 1, 1)
                       && !shortIntensityRange->intensity.validity,
                   "The missing tail of an intensity channel must be invalid without a mask.")) {
            return 1;
        }
    }

    {
        auto floatingInput = base;
        floatingInput.parts.at(1).samples = std::vector<double>{1.5, 2.5, 3.5, 4.5};
        floatingInput.parts.push_back({heliotis::FramePartKind::Unknown, "Blob", "Coord3D_ABC32f", 2, 2, 64,
                                       std::vector<double>{5.5, 6.5, 7.5, 8.5}});
        const auto floating = convert(floatingInput);
        const auto& result = floating.frame.value();
        const auto& image = result.images().front();
        const auto* source = sourceOfChannel(result, image.payload.channels.front());
        if (!check(floating.frame && result.images().size() == 1U
                       && image.payload.width == 2 && image.payload.height == 2
                       && source != nullptr && source->descriptor.id == "source.0:0.2"
                       && exact(imageStored(result, image, 0, 0), 5.5)
                       && exact(imageStored(result, image, 1, 1), 8.5)
                       && floating.anomalies.total() == 0U,
                   "A floating part must be an image of its floating samples.")) {
            return 1;
        }
    }

    {
        heliotis::Frame blobInput;
        blobInput.sequence = 22;
        blobInput.parts = {{heliotis::FramePartKind::Unknown, "Blob", "Mystery", 5, 1, 8,
                            std::vector<std::uint8_t>{1U, 2U, 3U, 4U, 5U}}};
        const auto blob = convert(blobInput);
        const RangeFrame* blobRange = rangeOf(blob);
        blobInput.parts.push_back({heliotis::FramePartKind::Unknown, "Blob2", "Mystery", 5, 1, 8,
                                   std::vector<std::uint8_t>{1U, 2U, 3U, 4U, 5U}});
        const auto blobImage = convert(blobInput);
        const std::array<std::uint8_t, 5> bytes{1U, 2U, 3U, 4U, 5U};
        const auto& blobResult = blob.frame.value();
        const auto& blobPreviewResult = blobImage.frame.value();
        const auto& blobPreview = blobPreviewResult.images().front();
        const auto* blobPreviewSource = sourceOfChannel(blobPreviewResult, blobPreview.payload.channels.front());
        if (!check(blobRange != nullptr && blobRange->width == 5 && blobRange->height == 1
                       && exact(physicalAt(blobResult, blobRange->z, 4, 0), 5.0)
                       && blob.anomalies.count == 0U,
                   "A raw-byte part must publish as a raw preview without a deviation.")
            || !check(blobImage.frame && blobPreviewResult.images().size() == 1U
                          && blobPreview.payload.width == 5 && blobPreview.payload.height == 1
                          && blobPreviewSource != nullptr
                          && blobPreviewSource->payload.partBytes.at(0).size() == bytes.size()
                          && std::memcmp(blobPreviewSource->payload.partBytes.at(0).data(), bytes.data(),
                                         bytes.size()) == 0,
                      "A raw-byte part must be an image of its bytes.")) {
            return 1;
        }
    }

    {
        auto mixedInput = base;
        mixedInput.parts.push_back({heliotis::FramePartKind::Confidence, "Confidence", "Mono16", 3, 1, 16,
                                    std::vector<std::uint16_t>{7U, 8U, 9U}});
        const auto mixed = convert(mixedInput);
        const RangeFrame* mixedRange = rangeOf(mixed);
        if (!check(mixed.frame && mixed.frame.value().ranges().size() == 1U
                       && mixed.frame.value().images().size() == 2U
                       && mixed.frame.value().images().back().descriptor.displayName == "Confidence"
                       && mixed.frame.value().images().back().payload.width == 3
                       && mixedRange != nullptr && !mixedRange->confidence
                       && exact(imageStored(mixed.frame.value(), mixed.frame.value().images().back(), 2, 0), 9.0),
                   "A part with a mismatching shape must publish beside the range and image.")
            || !check(mixed.anomalies.count == 1U
                          && mixed.anomalies.entries[0].reason == Reason::InvalidLayout
                          && mixed.anomalies.entries[0].affectedPart == 2U
                          && mixed.anomalies.entries[0].partCount == 3U
                          && mixed.anomalies.entries[0].readableBytes == 6U
                          && mixed.anomalies.entries[0].requiredBytes == 8U,
                      "A shape mismatch against the range grid must be counted.")) {
            return 1;
        }
    }

    {
        auto absentInput = base;
        absentInput.parts.at(1).samples = std::vector<std::uint16_t>{};
        const auto absent = convert(absentInput);
        if (!check(absent.frame && absent.frame.value().ranges().size() == 1U
                       && absent.frame.value().images().empty() && absent.anomalies.count == 1U
                       && absent.anomalies.entries[0].reason == Reason::MissingData
                       && absent.anomalies.entries[0].affectedPart == 1U,
                   "An empty part must be counted as MissingData without removing the range.")) {
            return 1;
        }
    }

    {
        heliotis::Frame crowded;
        crowded.sequence = 23;
        for (int part = 0; part < 12; ++part) {
            crowded.parts.push_back({heliotis::FramePartKind::Unknown, {}, "Mono16", 2, 2, 16,
                                     std::vector<std::uint16_t>{1U, 2U, 3U}});
        }
        crowded.anomalies.note(Reason::InvalidLayout, heliotis::HeliotisRangeRejection::noPart, 12U, 0U,
                               0U, 12U, 14U);
        const auto many = convert(crowded);
        if (!check(many.frame && many.frame.value().ranges().size() == 1U
                       && many.frame.value().images().size() == 11U
                       && many.anomalies.count == heliotis::HeliotisFrameAnomalies::capacity
                       && many.anomalies.total() == 13U && many.anomalies.overflow == 5U
                       && many.anomalies.overflowByReason[static_cast<std::size_t>(Reason::TruncatedData)]
                           == 5U
                       && many.anomalies.entries[0].reason == Reason::InvalidLayout
                       && many.anomalies.entries[0].frameSequence == 23U,
                   "A frame with more anomalies than the record holds must keep every count.")) {
            return 1;
        }
    }

    {
        heliotis::Frame missing;
        missing.sequence = 12;
        missing.parts = {{heliotis::FramePartKind::Range, "Range", "Mono16", 2, 2, 16,
                          std::vector<std::uint16_t>{}}};
        if (!check(!convert(missing).frame, "A frame without any usable part must not publish.")) return 1;
        if (!check(!convert(heliotis::Frame{}).frame, "An empty frame must not publish.")) return 1;
    }

    {
        // Calibration is computed in double precision from the stored sample.
        heliotis::Frame precise;
        precise.parts = {{heliotis::FramePartKind::Range, "Range", "Coord3D_ABC32f", 2, 1, 64,
                          std::vector<double>{16777216.0, 16777217.0}}};
        precise.scan3dGeometry = heliotis::Scan3dGeometry{"RectifiedC", "mm", 1.0, 1.0, 1.0,
                                                          0.0, 0.0, 0.0};
        const auto converted = convert(precise);
        const RangeFrame* preciseRange = rangeOf(converted);
        if (!check(converted.frame && preciseRange != nullptr
                       && physicalAt(converted.frame.value(), preciseRange->z, 0, 0)
                           == std::optional<double>(16777216.0)
                       && physicalAt(converted.frame.value(), preciseRange->z, 1, 0)
                           == std::optional<double>(16777217.0)
                       && storedAt(converted.frame.value(), preciseRange->z, 1, 0)
                           == std::optional<double>(16777217.0),
                   "Calibrated values must remain distinct in double precision.")) {
            return 1;
        }
    }

    {
        // A frame on a fixed buffer keeps the delivered samples in place.
        heliotis::Frame fixed;
        fixed.parts = {{heliotis::FramePartKind::Range, "Range", "Mono16", 2, 2, 16,
                        std::vector<std::uint16_t>{2U, 4U, 6U, 8U}}};
        auto& fixedSamples = std::get<std::vector<std::uint16_t>>(fixed.parts.front().samples);
        const auto* samples = fixedSamples.data();
        auto* bytes = reinterpret_cast<std::byte*>(fixedSamples.data());
        const std::size_t sampleBytes = fixed.parts.front().sampleBytes();
        FixedBufferSource source(bytes, sampleBytes);
        GraphicsFrameBuilder builder(source);
        const auto fixedConversion = heliotis::convertFrame(fixed, builder);
        const auto& fixedFrame = fixedConversion.frame.value();
        const auto* fixedSource = sourceById(fixedFrame, "source.0:0.0");
        if (!check(fixedConversion.frame && fixedSource != nullptr
                       && fixedSource->payload.partBytes.at(0).data()
                           == reinterpret_cast<const std::uint8_t*>(samples)
                       && fixedSource->payload.partBytes.at(0).size() == sampleBytes
                       && fixedFrame.ranges().size() == 1U
                       && exact(storedAt(fixedFrame, fixedFrame.ranges().front().payload.z, 1, 1), 8.0),
                   "A frame on a fixed buffer must keep the delivered samples in place.")) {
            return 1;
        }
    }

    {
        heliotis::Frame fixed;
        fixed.parts = {{heliotis::FramePartKind::Unknown, "Blob", "Mystery", 2, 2, 8,
                        std::vector<std::uint8_t>{1U, 2U, 3U, 4U}}};
        auto& fixedSamples = std::get<std::vector<std::uint8_t>>(fixed.parts.front().samples);
        auto* bytes = reinterpret_cast<std::byte*>(fixedSamples.data());
        const std::size_t sampleBytes = fixed.parts.front().sampleBytes();
        FixedBufferSource source(bytes, sampleBytes);
        GraphicsFrameBuilder builder(source);
        const auto fixedConversion = heliotis::convertFrame(fixed, builder);
        const auto& fixedFrame = fixedConversion.frame.value();
        const auto* original = sourceById(fixedFrame, "source.0:0.0");
        if (!check(fixedConversion.frame && original != nullptr
                       && original->payload.partBytes.at(0).data()
                           == reinterpret_cast<const std::uint8_t*>(fixedSamples.data())
                       && original->payload.layout.channels.size() == 1U
                       && physicalAt(fixedFrame, fixedFrame.ranges().front().payload.z, 1, 1)
                           == std::optional<double>(4.0),
                   "Raw bytes on a fixed buffer must keep the same received bytes in place.")) {
            return 1;
        }
    }

    if (!check(heliotis::frameFitWarning(Reason::None) == nullptr
                   && heliotis::frameFitWarning(Reason::TruncatedData) != nullptr
                   && heliotis::frameFitWarning(Reason::InvalidLayout) != nullptr
                   && heliotis::frameFitWarning(Reason::MissingData) != nullptr
                   && heliotis::frameFitWarning(Reason::InvalidDimensions) != nullptr
                   && heliotis::frameFitWarning(Reason::UnsupportedFormat) != nullptr
                   && std::string(heliotis::frameFitWarning(Reason::TruncatedData))
                       != std::string(heliotis::frameFitWarning(Reason::InvalidLayout)),
               "Each fitted reason needs its own constant warning text.")) {
        return 1;
    }

    return 0;
}
