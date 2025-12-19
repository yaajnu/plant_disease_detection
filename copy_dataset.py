"""
Script to copy all images from PlantVillage dataset to a single folder.
This script recursively finds all images in the source folder and copies them
to a flat directory structure (all images in one folder).
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm

# Configuration
SOURCE_DIR = r'C:\Projects\PlantVillage-Dataset\raw\color'
TARGET_DIR = r'plantdataset'  # Will be created in current directory

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

def collect_all_images(source_path):
    """Recursively collect all image file paths from source directory"""
    image_files = []
    source_path = Path(source_path)

    print(f"Scanning directory: {source_path}")

    # Walk through all subdirectories
    for file_path in source_path.rglob('*'):
        if file_path.is_file() and file_path.suffix in IMAGE_EXTENSIONS:
            image_files.append(file_path)

    return image_files

def copy_images_to_flat_directory(source_dir, target_dir):
    """Copy all images from nested folders to a single flat directory"""

    # Create target directory if it doesn't exist
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    print(f"\nSource directory: {source_dir}")
    print(f"Target directory: {target_path.absolute()}\n")

    # Collect all image files
    print("Step 1: Collecting all image files...")
    image_files = collect_all_images(source_dir)

    print(f"Found {len(image_files)} images\n")

    if len(image_files) == 0:
        print("ERROR: No images found in source directory!")
        print(f"Please verify that {source_dir} contains image files.")
        return

    # Check for duplicate filenames
    print("Step 2: Checking for duplicate filenames...")
    filenames = {}
    duplicates = []

    for img_path in image_files:
        filename = img_path.name
        if filename in filenames:
            duplicates.append((filename, filenames[filename], img_path))
        else:
            filenames[filename] = img_path

    if duplicates:
        print(f"WARNING: Found {len(duplicates)} duplicate filename(s):")
        for i, (filename, path1, path2) in enumerate(duplicates[:5], 1):
            print(f"  {i}. {filename}")
            print(f"     - {path1.parent}")
            print(f"     - {path2.parent}")
        if len(duplicates) > 5:
            print(f"  ... and {len(duplicates) - 5} more")
        print("\nDuplicates will be skipped (first occurrence will be kept).\n")
    else:
        print("No duplicate filenames found.\n")

    # Copy images
    print("Step 3: Copying images...")
    copied_count = 0
    skipped_count = 0
    error_count = 0

    for img_path in tqdm(image_files, desc="Copying images"):
        try:
            target_file = target_path / img_path.name

            # Skip if file already exists (duplicate filename)
            if target_file.exists():
                skipped_count += 1
                continue

            # Copy the file
            shutil.copy2(img_path, target_file)
            copied_count += 1

        except Exception as e:
            error_count += 1
            print(f"\nError copying {img_path.name}: {e}")

    # Summary
    print("\n" + "="*70)
    print("COPY COMPLETE!")
    print("="*70)
    print(f"Total images found:    {len(image_files)}")
    print(f"Successfully copied:   {copied_count}")
    print(f"Skipped (duplicates):  {skipped_count}")
    print(f"Errors:                {error_count}")
    print(f"\nAll images are now in: {target_path.absolute()}")
    print("="*70)

def verify_copy(source_dir, target_dir):
    """Verify that images were copied correctly"""
    print("\nStep 4: Verifying copy...")

    source_images = collect_all_images(source_dir)
    target_path = Path(target_dir)

    # Get unique filenames from source
    unique_source_files = set()
    for img in source_images:
        unique_source_files.add(img.name)

    # Count files in target
    target_files = list(target_path.glob('*'))
    target_image_files = [f for f in target_files if f.suffix in IMAGE_EXTENSIONS]

    print(f"Unique images in source: {len(unique_source_files)}")
    print(f"Images in target:        {len(target_image_files)}")

    if len(target_image_files) == len(unique_source_files):
        print("✓ Verification successful! All unique images copied.")
    else:
        print("⚠ Warning: Number of images doesn't match. Please check for errors.")

def main():
    print("="*70)
    print("PlantVillage Dataset Image Copier")
    print("="*70)

    # Check if source directory exists
    if not os.path.exists(SOURCE_DIR):
        print(f"\nERROR: Source directory not found!")
        print(f"Path: {SOURCE_DIR}")
        print("\nPlease update SOURCE_DIR in this script to point to your dataset.")
        return

    # Show what will happen
    print(f"\nThis will copy all images from:")
    print(f"  {SOURCE_DIR}")
    print(f"\nTo:")
    print(f"  {os.path.abspath(TARGET_DIR)}")
    print()

    # Perform the copy
    copy_images_to_flat_directory(SOURCE_DIR, TARGET_DIR)

    # Verify
    verify_copy(SOURCE_DIR, TARGET_DIR)

    print("\nYou can now update your train_clvit.py CONFIG:")
    print(f"  'data_path': r'{os.path.abspath(TARGET_DIR)}',")

if __name__ == "__main__":
    main()
