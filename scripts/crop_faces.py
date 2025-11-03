import os
from PIL import Image
from facenet_pytorch import MTCNN
import torch

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

mtcnn = MTCNN(
    image_size=160,
    margin=14,       
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    device=device
)

source_dirs = ['data/me', 'data/not_me']
dest_base_dir = 'data/cropped'

os.makedirs(os.path.join(dest_base_dir, 'me'), exist_ok=True)
os.makedirs(os.path.join(dest_base_dir, 'not_me'), exist_ok=True)

def process_and_crop_images():
    """Detects faces, crops them, and saves to the destination directory."""
    total_files = 0
    cropped_count = 0

    for source_dir in source_dirs:
        label = os.path.basename(source_dir)
        dest_dir = os.path.join(dest_base_dir, label)
        
        for filename in os.listdir(source_dir):
            total_files += 1
            source_path = os.path.join(source_dir, filename)
            
            try:
                img = Image.open(source_path).convert('RGB')
                img_cropped = mtcnn(img, save_path=os.path.join(dest_dir, filename))
                
                if img_cropped is not None:
                    print(f'Successfully cropped {source_path}')
                    cropped_count += 1
                else:
                    print(f'Could not detect a face in {source_path}')
            except Exception as e:
                print(f"Error processing file {source_path}: {e}")

    print(f"\nProcessing complete.")
    print(f"Total files processed: {total_files}")
    print(f"Faces cropped and saved: {cropped_count}")

if __name__ == '__main__':
    process_and_crop_images()