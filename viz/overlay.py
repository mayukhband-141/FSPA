import cv2
import numpy as np

from core.loader import load_image


def draw_analysis_overlay(image_path, result, output_path=None):
    img = load_image(image_path)
    overlay = img.copy()

    ellipse = result["ellipse"]
    center = (int(ellipse["center"][0]), int(ellipse["center"][1]))
    axes = (int(ellipse["width"] / 2), int(ellipse["length"] / 2))
    angle = int(ellipse["raw_angle"])

    cv2.ellipse(overlay, center, axes, angle, 0, 360, (0, 255, 0), 2)
    cv2.circle(overlay, center, 4, (0, 0, 255), -1)

    y_offset = 30
    line_height = 25

    lines = [
        f"Angle: {result['impact_angle_deg']:.1f} deg",
    ]
    if "velocity_m_s" in result:
        lines.append(f"Velocity: {result['velocity_m_s']:.2f} m/s")
    if "height_of_fall_m" in result:
        lines.append(f"Height: {result['height_of_fall_m']:.2f} m")
    if "turbulence_index" in result:
        lines.append(f"Turbulence: {result['turbulence_index']:.3f}")
    if "estimated_viscosity_Pas" in result:
        lines.append(f"Viscosity: {result['estimated_viscosity_Pas']:.6f} Pa*s")
    if "probable_liquid" in result:
        lines.append(f"Liquid: {result['probable_liquid']}")
    if "num_satellite_stains" in result:
        lines.append(f"Satellites: {result['num_satellite_stains']}")

    for line in lines:
        cv2.putText(overlay, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)
        y_offset += line_height

    if "tail_direction" in result:
        td = result["tail_direction"]
        tail_end = (int(center[0] + td[0] * 80), int(center[1] + td[1] * 80))
        cv2.arrowedLine(overlay, center, tail_end, (0, 0, 255), 2, tipLength=0.3)

    if output_path:
        cv2.imwrite(output_path, overlay)
        print(f"Overlay saved: {output_path}")

    return overlay
