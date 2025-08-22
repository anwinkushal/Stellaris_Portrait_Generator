import torch
# from ben2 import AutoModel # This line is commented out for local testing without the model
from PIL import Image
import io
import os
import glob
from ben2 import AutoModel

# The 'wand' library is required for saving DDS with mipmaps.
# You may need to install it: pip install Wand
# 'wand' also requires the ImageMagick software to be installed on your system.
try:
    from wand.image import Image as WandImage
except ImportError:
    print("Error: The 'wand' library is not installed. Please install it with 'pip install Wand'.")
    print("You must also install ImageMagick: https://imagemagick.org/script/download.php")
    exit()

def process_and_save_image(image_path, output_base_name, index):
    """
    Processes a single image: scales it, places it on a canvas,
    and saves it as both PNG and DDS formats.
    """
    try:
        # --- 1. Model Inference (or Image Loading) ---
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        original_image = Image.open(image_path)
        
        # For demonstration purposes, we'll use the original image as the 'foreground'.
        # In your actual use case, you would run the model inference here.
        model = AutoModel.from_pretrained("PramaLLC/BEN2") # repo_id
        model.to(device).eval()
        foreground = model.inference(original_image)
        foreground = original_image

        # --- 2. Image Scaling ---
        max_height = 341
        original_width, original_height = foreground.size
        aspect_ratio = original_width / original_height
        new_height = max_height
        new_width = int(aspect_ratio * new_height)
        scaled_image = foreground.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # --- 3. Canvas Creation ---
        canvas_width = 500
        canvas_height = 480
        canvas = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))

        # --- 4. Positioning and Pasting ---
        x_position = (canvas_width - new_width) // 2
        y_position = canvas_height - new_height
        canvas.paste(scaled_image, (x_position, y_position), scaled_image if scaled_image.mode == 'RGBA' else None)

        # --- 5. Save the Final Image in both PNG and DDS formats ---
        
        # Define output filenames with numerical suffix
        output_filename_png = f"{output_base_name}_{index}.png"
        output_filename_dds = f"{output_base_name}_{index}.dds"

        # --- Save as PNG ---
        png_path = os.path.join("PNG_Output", output_filename_png)
        canvas.save(png_path)
        print(f"Successfully saved PNG: {png_path}")

        # --- Save as DDS with Mipmaps ---
        with io.BytesIO() as buffer:
            canvas.save(buffer, format='PNG')
            buffer.seek(0)
            with WandImage(blob=buffer.read(), format='png') as img:
                img.options['dds:compression'] = 'dxt5' if canvas.mode == 'RGBA' else 'dxt1'
                img.options['dds:mipmaps'] = 'generate'
                dds_path = os.path.join("DDS_Output", output_filename_dds)
                img.save(filename=dds_path)
                print(f"Successfully saved DDS: {dds_path}")

    except FileNotFoundError:
        print(f"Error: Could not find image at '{image_path}'. Skipping.")
    except Exception as e:
        print(f"An error occurred while processing {image_path}: {e}")


def main():
    """
    Main function to handle user input for single or batch processing.
    """
    # --- Setup ---
    # Create output directories if they don't exist
    os.makedirs("PNG_Output", exist_ok=True)
    os.makedirs("DDS_Output", exist_ok=True)
    
    # Variable for the base name of the output files
    output_file_base_name = "human"

    # --- User Input for Mode Selection ---
    mode = input("Process a 'single' image or a 'batch' of images? (single/batch): ").lower()

    if mode == 'single':
        image_path = input("Enter the path to the image file: ")
        if os.path.exists(image_path):
            process_and_save_image(image_path, output_file_base_name, 1)
        else:
            print(f"Error: The file '{image_path}' does not exist.")

    elif mode == 'batch':
        folder_path = input("Enter the path to the folder containing images: ")
        # Ensure the folder path is valid
        if not os.path.isdir(folder_path):
            print(f"Error: The folder '{folder_path}' does not exist or is not a directory.")
            return
        # Find all common image types in the specified directory
        image_paths = glob.glob(os.path.join(folder_path, "*.jpg")) + \
                      glob.glob(os.path.join(folder_path, "*.jpeg")) + \
                      glob.glob(os.path.join(folder_path, "*.png"))

        if not image_paths:
            print(f"No images (.jpg, .jpeg, .png) found in the folder '{folder_path}' for batch processing.")
            return
        
        print(f"Found {len(image_paths)} images for batch processing.")
        for i, image_path in enumerate(image_paths):
            print(f"\n--- Processing image {i+1}/{len(image_paths)}: {image_path} ---")
            process_and_save_image(image_path, output_file_base_name, i + 1)
    else:
        print("Invalid mode selected. Please run the script again and choose 'single' or 'batch'.")

if __name__ == "__main__":
    main()
