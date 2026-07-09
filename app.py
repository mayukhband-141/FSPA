import os
import sys
import json

from core.loader import load_config, ensure_dirs, list_input_images, save_report
from analysis.pattern import PatternAnalyzer
from analysis.droplet import DropletPredictor
from viz.overlay import draw_analysis_overlay
from viz.reconstruction import SceneReconstructor


def print_header():
    print("=" * 60)
    print("  FSPA — Forensic Splatter Pattern Analyzer")
    print("=" * 60)


def analyze_single(cfg, image_path, analyzer):
    print(f"\n>>> {image_path}")
    result = analyzer.analyze(image_path)

    if result is None:
        print("    No splatter pattern detected.")
        return

    print(f"    Angle: {result['impact_angle_deg']:.1f} deg  |  "
          f"Velocity: {result.get('velocity_m_s', '?'):.2f} m/s  |  "
          f"Height: {result.get('height_of_fall_m', '?'):.2f} m")
    print(f"    Turbulence: {result['turbulence_index']:.4f}  |  "
          f"Liquid: {result.get('probable_liquid', '?')}  |  "
          f"Satellites: {result['num_satellite_stains']}")

    if cfg["output"]["save_overlay"]:
        base = os.path.basename(image_path)
        out_img = os.path.join(cfg["output"]["dir"], f"analyzed_{base}")
        draw_analysis_overlay(image_path, result, out_img)

    if cfg["output"]["save_report"]:
        report_path = os.path.join(cfg["output"]["dir"], f"report_{base}.json")
        save_report(result, report_path)


def mode_analyze(cfg):
    image_path = cfg["input"].get("image")
    analyzer = PatternAnalyzer(cfg)
    out_dir = cfg["output"]["dir"]
    ensure_dirs([out_dir])

    if image_path and os.path.exists(image_path):
        analyze_single(cfg, image_path, analyzer)
        return

    images = list_input_images("inputs")
    if not images:
        print("No images found in inputs/")
        print("Drop a splatter image into the inputs/ folder and run again.")
        return

    print(f"Found {len(images)} image(s) in inputs/. Processing all...")
    for img in images:
        analyze_single(cfg, img, analyzer)


def mode_predict(cfg):
    predictor = DropletPredictor(cfg)
    print("\n-- Predicting Splatter Pattern --")
    pattern = predictor.predict()

    for k, v in pattern.items():
        print(f"  {k.replace('_', ' ').title():<30} {v}")

    out_dir = cfg["output"]["dir"]
    ensure_dirs([out_dir])
    report_path = os.path.join(out_dir, "prediction_report.json")
    save_report(pattern, report_path)


def mode_reconstruct(cfg):
    images = cfg["input"].get("scene_images", [])
    if not images:
        images = list_input_images("inputs")
        if not images:
            print("No images found in inputs/ for reconstruction.")
            return
        images = images[:10]

    if not images:
        print("No scene images provided. Add paths to config.yaml under input.scene_images")
        return

    reconstructor = SceneReconstructor(cfg)
    out_dir = cfg["output"]["dir"]
    ensure_dirs([out_dir])
    reconstructor.reconstruct(images)


def main():
    print_header()
    cfg = load_config()
    mode = cfg.get("mode", "analyze")

    if mode == "analyze":
        mode_analyze(cfg)
    elif mode == "predict":
        mode_predict(cfg)
    elif mode == "reconstruct":
        mode_reconstruct(cfg)
    else:
        print(f"Unknown mode: {mode}")
        print("Valid modes: analyze, predict, reconstruct")


if __name__ == "__main__":
    main()
