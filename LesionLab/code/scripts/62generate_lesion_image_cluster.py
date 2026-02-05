import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import seaborn as sns

def convert_to_grayscale(image):
    """Convert RGB image to grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def calculate_lesion_histogram(image, mask, bins=256):
    """Calculate histogram of intensities within the lesion region."""
    # Convert image to grayscale if it's RGB
    gray_image = convert_to_grayscale(image)
    
    # Get intensities only within the lesion region
    lesion_intensities = gray_image[mask > 0]
    
    # Calculate histogram
    hist, bins = np.histogram(lesion_intensities, bins=bins, range=(0, 256))
    # Normalize histogram
    hist = hist / np.sum(hist)
    return hist, bins

def cluster_histograms(histograms, n_clusters=3):
    """Cluster histograms using K-means."""
    # Standardize the histograms
    scaler = StandardScaler()
    histograms_scaled = scaler.fit_transform(histograms)
    
    # Perform K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(histograms_scaled)
    
    return cluster_labels, kmeans.cluster_centers_

def plot_cluster_centers(centers, bins, output_dir):
    """Plot and save cluster centers."""
    plt.figure(figsize=(12, 8))
    for i, center in enumerate(centers):
        plt.plot(bins[:-1], center, label=f'Cluster {i+1}')
    
    plt.title('Cluster Centers of Lesion Intensity Histograms')
    plt.xlabel('Intensity')
    plt.ylabel('Normalized Frequency')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'cluster_centers.png'))
    plt.close()

def plot_histogram(hist, bins, save_path=None):
    """Plot and optionally save the histogram."""
    plt.figure(figsize=(10, 6))
    plt.bar(bins[:-1], hist, width=1)
    plt.title('Lesion Region Intensity Histogram')
    plt.xlabel('Intensity')
    plt.ylabel('Frequency')
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_tsne(histograms, cluster_labels, output_dir):
    """Create and save t-SNE visualization of the histograms."""
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    histograms_2d = tsne.fit_transform(histograms)
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Create scatter plot with different colors for each cluster
    scatter = plt.scatter(histograms_2d[:, 0], histograms_2d[:, 1], 
                         c=cluster_labels, cmap='viridis', 
                         alpha=0.6, s=100)
    
    # Add legend
    plt.legend(scatter.legend_elements()[0],
              [f'Cluster {i}' for i in range(len(np.unique(cluster_labels)))],
              title="Clusters",
              loc="upper right")
    
    plt.title('t-SNE Visualization of Lesion Histograms')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    
    # Save the plot
    plt.savefig(os.path.join(output_dir, 'tsne_visualization.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

def process_images(image_dir, label_dir, output_dir=None, n_clusters=3):
    """Process all images and their corresponding masks."""
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = sorted(image_dir.glob('*.png'))  # Adjust extension if needed
    
    # Store all histograms for clustering
    all_histograms = []
    valid_image_files = []
    
    for img_path in image_files:

        # Get corresponding mask file
        mask_path = label_dir / img_path.name
        
        if not mask_path.exists():
            print(f"Warning: No mask found for {img_path.name}")
            continue
        
        # Read image and mask
        image = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        if image is None or mask is None:
            print(f"Warning: Could not read {img_path.name} or its mask")
            continue
            
        if np.sum(mask) == 0:
            print(f"Warning: No lesion found in {img_path.name}")
            continue
        
        # Calculate histogram
        hist, bins = calculate_lesion_histogram(image, mask)
        all_histograms.append(hist)
        valid_image_files.append(img_path)
        
        # Plot and save individual histogram
        if output_dir:
            save_path = output_dir / f"{img_path.stem}_histogram.png"
            plot_histogram(hist, bins, save_path)
        else:
            plot_histogram(hist, bins)
    
    # Perform clustering if we have histograms
    if all_histograms:
        all_histograms = np.array(all_histograms)
        cluster_labels, centers = cluster_histograms(all_histograms, n_clusters)
        
        # Save clustering results
        if output_dir:
            # Save cluster assignments
            with open(output_dir / 'cluster_assignments.txt', 'w') as f:
                f.write("Image,Cluster\n")
                for img_path, label in zip(valid_image_files, cluster_labels):
                    f.write(f"{img_path.name},{label}\n")
            
            # Plot cluster centers
            plot_cluster_centers(centers, bins, output_dir)
            
            # Create t-SNE visualization
            plot_tsne(all_histograms, cluster_labels, output_dir)
            
            # Create subdirectories for each cluster
            for i in range(n_clusters):
                cluster_dir = output_dir / f'cluster_{i}'
                cluster_dir.mkdir(exist_ok=True)
                
                # Copy images to their respective cluster directories
                for img_path, label in zip(valid_image_files, cluster_labels):
                    if label == i:
                        # Copy the original image
                        src = img_path
                        dst = cluster_dir / img_path.name
                        import shutil
                        shutil.copy2(src, dst)

if __name__ == "__main__":
    # Example usage
    
    image_dir = "E:/code/FreestyleNet/dataset/MSD-LIVER/train/images"
    label_dir = "E:/code/FreestyleNet/dataset/MSD-LIVER/train/labels"
    output_dir = "E:/code/FreestyleNet/dataset/MSD-LIVER/train/lesion_intensity_histograms"
    
    # Number of clusters for K-means
    n_clusters = 3
    
    process_images(image_dir, label_dir, output_dir, n_clusters)
