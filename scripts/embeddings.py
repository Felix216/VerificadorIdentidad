import os
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from torchvision import transforms
import numpy as np
import pandas as pd

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def get_embedding(face_image):
    """Generates a 512-dimensional embedding for a given face image."""
    img_tensor = transform(face_image).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = resnet(img_tensor)
    return embedding.squeeze().cpu().numpy()

def process_images_and_generate_embeddings():
    """Processes all cropped images and saves embeddings and labels."""
    cropped_dir = 'data/cropped'
    all_embeddings = []
    all_labels = []
    
    for label_name in ['me', 'not_me']:
        label_dir = os.path.join(cropped_dir, label_name)
        if not os.path.isdir(label_dir):
            continue
            
        for filename in os.listdir(label_dir):
            try:
                img_path = os.path.join(label_dir, filename)
                img = Image.open(img_path)
                
                embedding = get_embedding(img)
                all_embeddings.append(embedding)
                all_labels.append(1 if label_name == 'me' else 0)
                print(f"Generated embedding for {filename}")
            except Exception as e:
                print(f"Could not process {filename}: {e}")

    np.save('models/embeddings.npy', np.array(all_embeddings))
    pd.DataFrame({'label': all_labels}).to_csv('models/labels.csv', index=False)
    
    print("\nEmbeddings and labels saved successfully.")
    print(f"Total embeddings generated: {len(all_embeddings)}")

if __name__ == '__main__':
    process_images_and_generate_embeddings()