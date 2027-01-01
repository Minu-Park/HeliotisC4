#pragma once

#include "HeliotisC4.h"
#include "HeliotisPartFit.h"

#include <cmath>
#include <optional>
#include <string_view>
#include <utility>

namespace heliotis::scan3d {

[[nodiscard]] inline bool equalAscii(std::string_view left, std::string_view right) noexcept
{
    if (left.size() != right.size()) return false;
    const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
    for (std::size_t i = 0; i < left.size(); ++i)
        if (lower(left[i]) != lower(right[i])) return false;
    return true;
}

[[nodiscard]] inline bool isRectifiedOutput(std::string_view mode) noexcept
{
    return equalAscii(mode, "RectifiedC");
}

/** Only a complete, supported mapping can describe physical coordinates. */
[[nodiscard]] inline bool hasUsableGeometry(const Scan3dGeometry& geometry) noexcept
{
    const auto unit = std::string_view(geometry.distanceUnit);
    if (!equalAscii(unit, "nm") && !equalAscii(unit, "um") && !equalAscii(unit, "mm")) return false;
    if (!partfit::isUsableScale(geometry.zScale) || !std::isfinite(geometry.zOffset)) return false;
    if (equalAscii(geometry.outputMode, "CalibratedC")) return true;
    return isRectifiedOutput(geometry.outputMode)
        && partfit::isUsableScale(geometry.xScale) && std::isfinite(geometry.xOffset)
        && partfit::isUsableScale(geometry.yScale) && std::isfinite(geometry.yOffset);
}

/** Read independently reported finite chunks. Empty strings / NaN mean unreported,
 * not identity or zero. Calling code validates the effective transform separately.
 * Do not read any axis if selection failed: the prior selected axis is not its data.
 */
template <typename ReadText, typename SelectAxis, typename ReadFloat>
[[nodiscard]] std::optional<Scan3dGeometry> readReportedGeometry(
    ReadText readText, SelectAxis selectAxis, ReadFloat readFloat)
{
    Scan3dGeometry facts;
    if (auto unit = readText("ChunkScan3dDistanceUnit")) facts.distanceUnit = std::move(*unit);
    if (auto mode = readText("ChunkScan3dOutputMode")) facts.outputMode = std::move(*mode);
    const auto readAxis = [&](const char* axis, double& scale, double& offset) {
        if (!selectAxis(axis)) return;
        const auto readScale = readFloat("ChunkScan3dCoordinateScale");
        const auto readOffset = readFloat("ChunkScan3dCoordinateOffset");
        if (readScale && std::isfinite(*readScale)) scale = *readScale;
        if (readOffset && std::isfinite(*readOffset)) offset = *readOffset;
    };
    readAxis("CoordinateC", facts.zScale, facts.zOffset);
    if (isRectifiedOutput(facts.outputMode)) {
        readAxis("CoordinateA", facts.xScale, facts.xOffset);
        readAxis("CoordinateB", facts.yScale, facts.yOffset);
    }
    if (facts.outputMode.empty() && facts.distanceUnit.empty()
        && !std::isfinite(facts.zScale) && !std::isfinite(facts.zOffset)
        && !std::isfinite(facts.xScale) && !std::isfinite(facts.xOffset)
        && !std::isfinite(facts.yScale) && !std::isfinite(facts.yOffset)) return std::nullopt;
    return facts;
}

} // namespace heliotis::scan3d
