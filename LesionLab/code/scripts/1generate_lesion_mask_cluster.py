import os
import numpy as np
import cv2
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from pathlib import Path
from skimage import measure
from scipy import stats

def extract_lesion_features(lesion_mask):
    """
    Extract features from lesion mask.
    
    Args:
        lesion_mask: Binary mask of lesions
        
    Returns:
        features: Array of lesion features
    """
    # Find connected components in lesion mask
    labeled_lesions = measure.label(lesion_mask)
    regions = measure.regionprops(labeled_lesions)
    
    if not regions:
        return np.zeros(14)  # Return zeros if no lesions found
    
    # Calculate number of lesions
    num_lesions = len(regions)
    
    # Calculate features for each lesion
    lesion_features = []
    for region in regions:
        # Basic shape features
        area = region.area
        perimeter = region.perimeter
        eccentricity = region.eccentricity
        solidity = region.solidity
        extent = region.extent  # Ratio of area to bounding box area
        convex_area = region.convex_area
        convexity = convex_area / area if area > 0 else 0
        
        # Advanced shape features
        major_axis_length = region.major_axis_length
        minor_axis_length = region.minor_axis_length
        aspect_ratio = major_axis_length / minor_axis_length if minor_axis_length > 0 else 0
        
        # Additional shape features
        equivalent_diameter = region.equivalent_diameter  # Diameter of circle with same area
        compactness = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0  # Circularity
        rectangularity = area / (major_axis_length * minor_axis_length) if major_axis_length * minor_axis_length > 0 else 0
        circularity = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0
        roundness = (4 * area) / (np.pi * major_axis_length * major_axis_length) if major_axis_length > 0 else 0
        
        # Location features
        centroid = region.centroid
        bbox = region.bbox
        height = bbox[2] - bbox[0]
        width = bbox[3] - bbox[1]
        
        # Combine features for this lesion
        lesion_feature = [
            area,                    # 0: Lesion area
            perimeter,               # 1: Lesion perimeter
            eccentricity,            # 2: How elongated the lesion is
            solidity,                # 3: How dense the lesion is
            extent,                  # 4: Ratio of area to bounding box area
            convexity,               # 5: Convexity measure
            aspect_ratio,            # 6: Ratio of major to minor axis
            equivalent_diameter,     # 7: Diameter of circle with same area
            compactness,             # 8: Circularity measure
            rectangularity,          # 9: How rectangular the shape is
            circularity,             # 10: Another circularity measure
            roundness,               # 11: Roundness measure
            height / width if width > 0 else 0  # 12: Height to width ratio
        ]
        lesion_features.append(lesion_feature)
    
    # Convert to numpy array
    lesion_features = np.array(lesion_features)
    
    # Calculate aggregate statistics for multiple lesions
    if num_lesions > 1:
        # Calculate mean and std of features across all lesions
        mean_features = np.mean(lesion_features, axis=0)
        std_features = np.std(lesion_features, axis=0)
        
        # Calculate total area and average area
        total_area = np.sum(lesion_features[:, 0])
        avg_area = mean_features[0]
        
        # Calculate area ratio (largest to smallest lesion)
        area_ratio = np.max(lesion_features[:, 0]) / np.min(lesion_features[:, 0]) if np.min(lesion_features[:, 0]) > 0 else 0
        
        # Combine all features
        features = np.concatenate([
            [num_lesions],           # Number of lesions
            mean_features,           # Mean of all features
            std_features,            # Std of all features
            [total_area],            # Total area of all lesions
            [avg_area],              # Average area of lesions
            [area_ratio]             # Ratio of largest to smallest lesion
        ])
    else:
        # For single lesion, use its features directly
        features = np.concatenate([
            [1],                     # Number of lesions
            lesion_features[0],      # Features of the single lesion
            np.zeros(13),            # Std features (all zeros for single lesion)
            [lesion_features[0, 0]], # Total area (same as single lesion area)
            [lesion_features[0, 0]], # Average area (same as single lesion area)
            [1.0]                    # Area ratio (1.0 for single lesion)
        ])
    
    return features

def print_cluster_summary(cluster_id, cluster_features, feature_names):
    """
    Print detailed summary of a cluster's features.
    
    Args:
        cluster_id: ID of the cluster
        cluster_features: Features of all images in the cluster
        feature_names: Names of the features
    """
    print(f"\nCluster {cluster_id} Summary:")
    print("=" * 50)
    
    # Calculate statistics for each feature
    for i, name in enumerate(feature_names):
        values = cluster_features[:, i]
        mean = np.mean(values)
        std = np.std(values)
        median = np.median(values)
        q1, q3 = np.percentile(values, [25, 75])
        
        print(f"\n{name}:")
        print(f"  Mean: {mean:.2f} ± {std:.2f}")
        print(f"  Median: {median:.2f}")
        print(f"  Range: [{q1:.2f}, {q3:.2f}]")
    
    # Print additional insights
    print("\nKey Characteristics:")
    print("-" * 30)
    
    # Lesion count characteristics
    avg_num_lesions = np.mean(cluster_features[:, 0])
    print(f"Average Number of Lesions: {avg_num_lesions:.2f}")
    
    # Size characteristics
    avg_total_area = np.mean(cluster_features[:, 27])  # Total area index
    avg_avg_area = np.mean(cluster_features[:, 28])    # Average area index
    print(f"Average Total Lesion Area: {avg_total_area:.2f} pixels")
    print(f"Average Lesion Area: {avg_avg_area:.2f} pixels")
    
    # Shape characteristics
    avg_eccentricity = np.mean(cluster_features[:, 2])
    avg_solidity = np.mean(cluster_features[:, 3])
    avg_circularity = np.mean(cluster_features[:, 10])
    print(f"Average Eccentricity: {avg_eccentricity:.2f} (0=circular, 1=linear)")
    print(f"Average Solidity: {avg_solidity:.2f} (1=solid, <1=irregular)")
    print(f"Average Circularity: {avg_circularity:.2f} (1=perfect circle, <1=irregular)")
    
    # Multiple lesion characteristics
    if avg_num_lesions > 1:
        avg_area_ratio = np.mean(cluster_features[:, 29])  # Area ratio index
        print(f"Average Area Ratio (Largest/Smallest): {avg_area_ratio:.2f}")

def process_image(image_path, lung_mask_path):
    """
    Process a single image to extract lesion mask and features for left and right lungs.
    
    Args:
        image_path (str): Path to the input image
        lung_mask_path (str): Path to the lung mask image
        
    Returns:
        tuple: (left_features, right_features, left_image, right_image, has_left_lesions, has_right_lesions)
    """
    # Read image and lung mask
    img = cv2.imread(str(image_path))
    lung_mask = cv2.imread(str(lung_mask_path), cv2.IMREAD_GRAYSCALE)
    
    if img is None or lung_mask is None:
        raise ValueError(f"Could not read image or mask at {image_path} or {lung_mask_path}")
    
    # Convert BGR to RGB (OpenCV reads in BGR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Extract red channel for lesions
    red_channel = img_rgb[:, :, 0]
    
    # Create lesion mask
    lesion_mask = np.zeros_like(red_channel, dtype=np.uint8)
    lesion_mask[red_channel > 10] = 1
    
    # Separate left and right lung lesions
    # Left lung: values 1 or 2
    # Right lung: values 3 or 4
    left_lung_mask = np.logical_or(lung_mask == 1, lung_mask == 2).astype(np.uint8)
    right_lung_mask = np.logical_or(lung_mask == 3, lung_mask == 4).astype(np.uint8)
    
    # Get lesions for each lung
    left_lesion_mask = lesion_mask * left_lung_mask
    right_lesion_mask = lesion_mask * right_lung_mask
    
    # Extract features for each lung
    left_features = extract_lesion_features(left_lesion_mask)
    right_features = extract_lesion_features(right_lesion_mask)
    
    # Create separate images for each lung
    left_image = img_rgb.copy()
    right_image = img_rgb.copy()
    
    # Create visualization for each lung
    # For left lung: show left lung region in gray and lesions in red
    left_image[left_lung_mask == 0] = 0  # Set non-left-lung areas to black
    left_image[left_lung_mask == 1] = left_image[left_lung_mask == 1] * 0.5  # Make lung region gray
    left_image[left_lesion_mask == 1] = [255, 0, 0]  # Make lesions red
    
    # For right lung: show right lung region in gray and lesions in red
    right_image[right_lung_mask == 0] = 0  # Set non-right-lung areas to black
    right_image[right_lung_mask == 1] = right_image[right_lung_mask == 1] * 0.5  # Make lung region gray
    right_image[right_lesion_mask == 1] = [255, 0, 0]  # Make lesions red
    
    # Check if there are any lesions in each lung
    has_left_lesions = np.any(left_lesion_mask)
    has_right_lesions = np.any(right_lesion_mask)
    
    # Print debug information
    print(f"Lung mask unique values: {np.unique(lung_mask)}")
    print(f"Left lung mask unique values: {np.unique(left_lung_mask)}")
    print(f"Right lung mask unique values: {np.unique(right_lung_mask)}")
    print(f"Left lesion mask unique values: {np.unique(left_lesion_mask)}")
    print(f"Right lesion mask unique values: {np.unique(right_lesion_mask)}")
    print(f"Has left lesions: {has_left_lesions}")
    print(f"Has right lesions: {has_right_lesions}")
    
    return left_features, right_features, left_image, right_image, has_left_lesions, has_right_lesions

def process_image_folder(image_folders, label_folders):
    """
    Process all images in multiple folders and perform clustering on the images.
    
    Args:
        image_folders (list): List of paths to folders containing images
        label_folders (list): List of paths to folders containing lung masks
    """
    # Create output directory for results
    output_dir = Path(image_folders[0]).parent / "clustered_lesions"
    output_dir.mkdir(exist_ok=True)
    
    # Lists to store image data
    all_features = []
    all_images = []
    image_names = []
    lung_sides = []  # Store whether each image is from left or right lung
    source_folders = []  # Store which folder each image came from
    
    # Feature names for summary
    feature_names = [
        "Number of Lesions",
        "Area (Mean)", "Perimeter (Mean)", "Eccentricity (Mean)", "Solidity (Mean)", 
        "Extent (Mean)", "Convexity (Mean)", "Aspect Ratio (Mean)", "Equivalent Diameter (Mean)",
        "Compactness (Mean)", "Rectangularity (Mean)", "Circularity (Mean)", "Roundness (Mean)",
        "Height/Width Ratio (Mean)",
        "Area (Std)", "Perimeter (Std)", "Eccentricity (Std)", "Solidity (Std)",
        "Extent (Std)", "Convexity (Std)", "Aspect Ratio (Std)", "Equivalent Diameter (Std)",
        "Compactness (Std)", "Rectangularity (Std)", "Circularity (Std)", "Roundness (Std)",
        "Height/Width Ratio (Std)",
        "Total Area", "Average Area", "Area Ratio"
    ]
    
    # Process each folder pair
    for img_folder, label_folder in zip(image_folders, label_folders):
        img_folder = Path(img_folder)
        label_folder = Path(label_folder)
        folder_name = img_folder.name
        
        print(f"\nProcessing folder: {folder_name}")
        
        # Process each image in the folder
        for img_path in img_folder.glob("*.png"):  # Adjust extension if needed
            try:
                print(f"\nProcessing {img_path.name}...")
                
                # Get corresponding lung mask path
                lung_mask_path = label_folder / img_path.name
                
                # Process the image
                left_feat, right_feat, left_img, right_img, has_left, has_right = process_image(img_path, lung_mask_path)
                
                # Resize images for visualization
                target_size = (512, 512)
                left_img = cv2.resize(left_img, target_size)
                right_img = cv2.resize(right_img, target_size)
                
                # Store features and images for each lung if they have lesions
                if has_left:
                    all_features.append(left_feat)
                    all_images.append(left_img)
                    image_names.append(f"{folder_name}_{img_path.stem}_left")
                    lung_sides.append("left")
                    source_folders.append(folder_name)
                    print(f"Added left lung image: {folder_name}_{img_path.stem}_left")
                
                if has_right:
                    all_features.append(right_feat)
                    all_images.append(right_img)
                    image_names.append(f"{folder_name}_{img_path.stem}_right")
                    lung_sides.append("right")
                    source_folders.append(folder_name)
                    print(f"Added right lung image: {folder_name}_{img_path.stem}_right")
                    
            except Exception as e:
                print(f"Error processing {img_path.name}: {str(e)}")
    
    print(f"\nTotal images: {len(all_features)}")
    
    if len(all_features) > 0:
        # Convert to numpy array
        all_features = np.array(all_features)
        
        # Define feature weights
        feature_weights = np.ones(30)  # Initialize all weights to 1
        
        # Lesion number weight (index 0)
        feature_weights[0] = 2.0
        
        # Size-related features weights (indices 1, 27, 28)
        feature_weights[1] = 2.0    # Area (Mean)
        feature_weights[27] = 2.0   # Total Area
        feature_weights[28] = 2.0   # Average Area
        
        # Shape-related features weights (indices 2-12)
        shape_indices = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # Eccentricity to Height/Width Ratio
        feature_weights[shape_indices] = 2.0
        
        # Apply weights to features
        weighted_features = all_features * feature_weights
        
        # Perform PCA
        n_components = min(30, len(weighted_features))  # Use up to 30 components or number of samples
        pca = PCA(n_components=n_components)
        features_pca = pca.fit_transform(weighted_features)
        
        # Print explained variance ratio
        explained_variance = np.sum(pca.explained_variance_ratio_)
        print(f"\nPCA explained variance ratio: {explained_variance:.3f}")
        
        # Print feature importance
        print("\nFeature Importance (based on PCA components):")
        print("-" * 50)
        for i, (name, weight) in enumerate(zip(feature_names, feature_weights)):
            print(f"{name}: Weight = {weight:.1f}")
        
        # Perform K-means Clustering
        print("\nPerforming K-means Clustering...")
        
        # Initialize K-means
        n_clusters = 2 # Fixed number of clusters
        kmeans = KMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=10,
            max_iter=300,
            random_state=42
        )
        
        # Fit and predict clusters
        clusters = kmeans.fit_predict(features_pca)
        
        # Print cluster information
        print(f"\nNumber of clusters: {n_clusters}")
        
        # Print cluster sizes and silhouette scores
        print("\nCluster Analysis:")
        print("-" * 50)
        for i in range(n_clusters):
            cluster_indices = np.where(clusters == i)[0]
            cluster_size = len(cluster_indices)
            print(f"\nCluster {i}:")
            print(f"Size: {cluster_size} samples")
            
            # Only calculate silhouette score if cluster has more than 1 sample
            if cluster_size > 1:
                try:
                    cluster_silhouette = silhouette_score(features_pca[cluster_indices], 
                                                        clusters[cluster_indices])
                    print(f"Silhouette Score: {cluster_silhouette:.3f}")
                except ValueError:
                    print("Silhouette Score: N/A (insufficient samples)")
            else:
                print("Silhouette Score: N/A (single sample)")
            
            # Calculate distance to center
            if cluster_size > 0:
                center_dist = np.mean(np.linalg.norm(features_pca[cluster_indices] - kmeans.cluster_centers_[i], axis=1))
                print(f"Distance to Center: {center_dist:.3f}")
            else:
                print("Distance to Center: N/A (empty cluster)")
        
        # Print detailed summary for each cluster
        for i in range(n_clusters):
            cluster_indices = np.where(clusters == i)[0]
            cluster_features = all_features[cluster_indices]  # Use original features for summary
            print_cluster_summary(i, cluster_features, feature_names)
        
        # Save clustering results
        np.save(str(output_dir / "all_clusters.npy"), clusters)
        np.save(str(output_dir / "cluster_centers.npy"), kmeans.cluster_centers_)
        np.save(str(output_dir / "pca_components.npy"), pca.components_)
        np.save(str(output_dir / "pca_explained_variance.npy"), pca.explained_variance_ratio_)
        np.save(str(output_dir / "feature_weights.npy"), feature_weights)
        
        # Create cluster directories and save images
        for cluster_id in range(n_clusters):
            cluster_dir = output_dir / f"cluster_{cluster_id}"
            cluster_dir.mkdir(exist_ok=True)
            
            # Get indices for this cluster
            cluster_indices = np.where(clusters == cluster_id)[0]
            
            # Save images for this cluster
            for idx in cluster_indices:
                img_name = image_names[idx]
                cv2.imwrite(str(cluster_dir / f"{img_name}.png"), 
                          cv2.cvtColor(all_images[idx], cv2.COLOR_RGB2BGR))
        
        # Create mapping file
        with open(output_dir / "lung_cluster_mapping.txt", "w") as f:
            f.write("Image Name, Source Folder, Lung Side, Cluster\n")
            for i, (name, folder, side, cluster) in enumerate(zip(image_names, source_folders, lung_sides, clusters)):
                f.write(f"{name}, {folder}, {side}, {cluster}\n")
        
        # Perform t-SNE visualization
        tsne = TSNE(n_components=2, 
                   perplexity=min(30, len(features_pca)-1),
                   n_iter=1000,
                   random_state=42)
        features_2d = tsne.fit_transform(features_pca)
        
        # Create t-SNE plot
        plt.figure(figsize=(15, 12))
        scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], 
                            c=clusters, 
                            cmap='tab10',
                            s=100,
                            alpha=0.6)
        
        # Add legend
        legend1 = plt.legend(*scatter.legend_elements(),
                           title="Clusters",
                           loc="upper right")
        plt.gca().add_artist(legend1)
        
        plt.title('t-SNE Visualization of Image Clusters\nBased on Weighted Lesion Characteristics\n(K-means Clustering)', 
                 fontsize=14, pad=20)
        plt.xlabel('t-SNE 1', fontsize=12)
        plt.ylabel('t-SNE 2', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.3)
        
        # Save visualization
        plt.savefig(str(output_dir / 'tsne_visualization.png'), 
                   bbox_inches='tight', 
                   dpi=300,
                   facecolor='white',
                   edgecolor='none')
        plt.close()

if __name__ == "__main__":
    # Example usage with multiple folders
    image_folders = [
        "E:/code/FreestyleNet/dataset/MSD-LIVER-MASK/train/images",
        "E:/code/FreestyleNet/dataset/MSD-LIVER-MASK/test/images"  # Add your second folder here
    ]
    label_folders = [
        "E:/code/FreestyleNet/dataset/MSD-LIVER-MASK/train/labels",
        "E:/code/FreestyleNet/dataset/MSD-LIVER-MASK/test/labels"  # Add your second label folder here
    ]
    process_image_folder(image_folders, label_folders)
