import cv2
import numpy as np
import os

def analyze_droplet(image_path, output_dir):
    # 1. Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image from {image_path}")
        return
    
    orig_display = img.copy()
    
    # 2. Computer Vision Preprocessing
    # Convert to grayscale and blur slightly to reduce camera noise
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive Thresholding: Turns the image purely Black & White
    # Adjust the '11' or '2' if your lighting conditions are dark
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # 3. Find the borders (contours) of the splatter
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print("No droplet splatters detected in the image.")
        return
    
    # Sort by area and grab the largest stain found in the photo
    main_contour = max(contours, key=cv2.contourArea)
    
    # We need at least 5 points to fit a reliable ellipse matrix
    if len(main_contour) >= 5:
        # 4. Fit an ellipse over the droplet stain
        ellipse = cv2.fitEllipse(main_contour)
        (x, y), (width, length), rotation_angle = ellipse
        
        # Avoid division by zero bugs
        if length == 0: length = 0.001
        
        # 5. Core Forensic Physics Equation: θ = arcsin(W / L)
        # Ensure ratio doesn't exceed 1.0 due to pixel pixelation noise
        ratio = min(width / length, 1.0)
        impact_angle_rad = np.arcsin(ratio)
        impact_angle_deg = np.degrees(impact_angle_rad)
        
        # 6. Draw the vector diagnostics onto the image
        cv2.ellipse(orig_display, ellipse, (0, 255, 0), 2) # Green ellipse border
        cv2.circle(orig_display, (int(x), int(y)), 4, (0, 0, 255), -1) # Red center axis point
        
        # Print results over the image
        text = f"Calculated Angle: {impact_angle_deg:.1f} deg"
        cv2.putText(orig_display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Save output image
        base_name = os.path.basename(image_path)
        output_path = os.path.join(output_dir, f"analyzed_{base_name}")
        cv2.imwrite(output_path, orig_display)
        
        print(f"\n[SUCCESS] Analyzed: {base_name}")
        print(f"--> Measured Width: {width:.2f}px | Length: {length:.2f}px")
        print(f"--> Extracted Impact Angle: {impact_angle_deg:.2f}°")
        print(f"--> Diagnostic image saved to: {output_path}\n")
        
    else:
        print("The droplet pattern found was too small or distorted to fit a geometric ellipse.")

if __name__ == "__main__":
    # Define our standard paths
    INPUT_FILE = "inputs/test_splatter.png"
    OUTPUT_FOLDER = "outputs"
    
    # Create folders automatically if you forgot to make them
    os.makedirs("inputs", exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    if not os.path.exists(INPUT_FILE):
        print(f"Setup complete! Please drop a test image into the 'inputs/' folder and rename it to 'test_splatter.png'. Then re-run app.py.")
    else:
        analyze_droplet(INPUT_FILE, OUTPUT_FOLDER)