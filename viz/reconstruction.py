import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from core.loader import load_config, load_image, list_input_images
from core.ellipse import fit_ellipse, compute_impact_angle, get_direction_vector
from analysis.pattern import PatternAnalyzer


class SceneReconstructor:
    def __init__(self, config):
        self.cfg = config
        self.analyzer = PatternAnalyzer(config)

    def analyze_scene(self, image_paths):
        stains = []
        for path in image_paths:
            result = self.analyzer.analyze(path)
            if result:
                stains.append(result)
                print(f"  {path}: angle={result['impact_angle_deg']:.1f} deg")
            else:
                print(f"  {path}: no stain detected")
        return stains

    def compute_3d_origins(self, stains):
        origins = []
        for s in stains:
            angle = np.radians(s["impact_angle_deg"])
            if "tail_direction" in s:
                td = s["tail_direction"]
            else:
                td = s["direction_2d"]

            cx, cy = s["ellipse"]["center"]
            cos_a = np.cos(angle)
            tan_a = np.tan(angle) if abs(np.cos(angle)) > 0.01 else 10.0

            z_dist = abs(1.0 / tan_a) if tan_a != 0 else 5.0
            x_origin = cx + td[0] * z_dist * 50
            y_origin = cy + td[1] * z_dist * 50
            z_origin = 0

            origins.append({
                "stain_center": (cx, cy),
                "origin_3d": (float(x_origin), float(y_origin), float(z_origin)),
                "trajectory": td,
                "angle_deg": s["impact_angle_deg"],
            })
        return origins

    def plot_scene(self, stains, origins, output_path="outputs/reconstruction_3d.png"):
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")

        for s, o in zip(stains, origins):
            cx, cy = o["stain_center"]
            ox, oy, oz = o["origin_3d"]
            td = o["trajectory"]

            impact_x = cx * 0.5
            impact_y = cy * 0.5
            impact_z = 0

            ax.scatter(impact_x, impact_y, impact_z, c="red", s=60, marker="o")
            ax.scatter(ox, oy, oz, c="blue", s=80, marker="^")

            line_pts = 20
            xs = np.linspace(ox, impact_x, line_pts)
            ys = np.linspace(oy, impact_y, line_pts)
            zs = np.linspace(oz, impact_z, line_pts)
            ax.plot(xs, ys, zs, "gray", alpha=0.6)

        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.set_title("3D Splatter Scene Reconstruction")

        all_x = []
        all_y = []
        all_z = []
        for o in origins:
            ox, oy, oz = o["origin_3d"]
            cx, cy = o["stain_center"]
            all_x.extend([ox, cx * 0.5])
            all_y.extend([oy, cy * 0.5])
            all_z.extend([oz, 0])
        if all_x:
            margin = 20
            ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
            ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
            ax.set_zlim(-10, max(all_z) + margin)

        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"3D reconstruction saved: {output_path}")

        return str(output_path)

    def reconstruct(self, image_paths):
        print("Analyzing scene images for 3D reconstruction...")
        stains = self.analyze_scene(image_paths)
        if not stains:
            print("No stains detected in any image.")
            return None

        if len(stains) < 2:
            print("Need at least 2 stains for 3D reconstruction.")
            origins = self.compute_3d_origins(stains)
            out = self.cfg["output"]["dir"] + "/reconstruction_3d.png"
            self.plot_scene(stains, origins, out)
            return origins

        origins = self.compute_3d_origins(stains)
        out = self.cfg["output"]["dir"] + "/reconstruction_3d.png"
        self.plot_scene(stains, origins, out)

        origin_points = np.array([o["origin_3d"] for o in origins])
        mean_origin = np.mean(origin_points, axis=0)
        print(f"\nEstimated origin (mean): X={mean_origin[0]:.1f}, Y={mean_origin[1]:.1f}, Z={mean_origin[2]:.1f}")

        return origins
