import os
import zipfile
import random
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import pickle
import warnings

THRESHOLD = 40
IMG_SIZE = (64, 64)  
TAU = 30  # consider adaptive methods for adjusting 
DEBUG = True
DELTA = 1

def get_binary_motion_signal(frame_current, frame_previous, threshold=THRESHOLD):
    """
    Compute binary motion signal using frame differencing.

    Args:
        frame_current: Current frame (grayscale).
        frame_previous: Previous frame (grayscale).
        threshold: Motion sensitivity threshold (ξ).

    Returns:
        Binary motion signal (ψ).
    """
    gray_current = cv2.cvtColor(frame_current, cv2.COLOR_BGR2GRAY)
    gray_previous = cv2.cvtColor(frame_previous, cv2.COLOR_BGR2GRAY)
    diff = np.abs(gray_current.astype(float) - gray_previous.astype(float))
    diff = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    binary_motion = np.zeros_like(diff, dtype=np.uint8)
    binary_motion[diff >= threshold] = 1  
    kernel = np.ones((3, 3), np.uint8)
    binary_motion = cv2.morphologyEx(binary_motion, cv2.MORPH_OPEN, kernel)
    return binary_motion

def compute_mhi(binary_frames, tau, delta=DELTA):
    """
    Compute the Motion History Image (MHI).

    Args:
        binary_frames: List of binary motion signals (ψ).
        tau: Temporal extent of motion.
        delta: Decay parameter.


    Returns:
        MHI (Hτ).
    """
    #print(binary_frames[0].shape)
    h, w = binary_frames[0].shape
    mhi = np.zeros((h, w), dtype=np.float32)
    #weight_matrix = cv2.getGaussianKernel(h, 50) @ cv2.getGaussianKernel(w, 50).T


    for t, binary_frame in enumerate(binary_frames, start=1):
        mhi[binary_frame == 1] = tau
        mhi[binary_frame == 0] = np.maximum(mhi[binary_frame == 0] - delta, 0)
        #mhi[binary_frame == 0] = np.maximum(mhi[binary_frame == 0] - delta * weight_matrix[binary_frame == 0], 0)

    mhi_normalized = np.uint8((mhi / tau) * 255)
    return mhi_normalized

def compute_mei(binary_frames):
    """
    Compute the Motion Energy Image (MEI) from binary motion frames. """
    # Compute pixel-wise maximum projection
    mei = np.max(binary_frames, axis=0)
    return np.uint8(mei * 255)

def compute_hog(image):
    """
    Compute Histogram of Oriented Gradients (HOG) features using OpenCV.
    
    Parameters:
    - image: Grayscale image (2D numpy array).
    
    Returns:
    - hog_features: 1D numpy array of HOG feature descriptors.
    """
    image = cv2.resize(image, (64, 128))
    hog = cv2.HOGDescriptor()
    hog_features = hog.compute(image)
    #print(hog_features)
    return hog_features.flatten()

def compute_mei_features(mei):
    """
    Extract shape-based features from the MEI.

    Parameters:
    - mei: Motion Energy Image (2D binary numpy array).

    Returns:
    - features: List of shape-based features (area, perimeter, aspect ratio, etc.).
    """
    area = np.sum(mei > 0)
    contours, _ = cv2.findContours(mei, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        perimeter = cv2.arcLength(contours[0], True)
        x, y, w, h = cv2.boundingRect(contours[0])
        aspect_ratio = float(w) / h
        compactness = (perimeter ** 2) / area if area > 0 else 0
        extent = area / (w * h) if w > 0 and h > 0 else 0
    else:
        print("Defaulting to 0... no MEI features found")
        perimeter = 0
        aspect_ratio = 0
        compactness = 0
        extent = 0
    return [area, perimeter, aspect_ratio, compactness, extent]

def calculate_moments(image):
    """
    Compute scale-invariant moments for pq ∈ {20, 11, 02, 30, 21, 12, 03, 22}.
    
    Args:
        image (numpy.array): Input grayscale or binary image.

    Returns:
        list: Eight scale-invariant moments (v20, v11, v02, v30, v21, v12, v03, v22).
    """
    h, w = image.shape
    M = cv2.moments(image, binaryImage=True)

    if M["m00"] == 0:
        return [0] * 8 

    x_bar = M["m10"] / M["m00"]
    y_bar = M["m01"] / M["m00"]

    # upq
    mu20 = sum((x - x_bar)**2 * image[y, x] for y in range(h) for x in range(w))
    mu02 = sum((y - y_bar)**2 * image[y, x] for y in range(h) for x in range(w))
    mu11 = sum((x - x_bar) * (y - y_bar) * image[y, x] for y in range(h) for x in range(w))
    mu30 = sum((x - x_bar)**3 * image[y, x] for y in range(h) for x in range(w))
    mu03 = sum((y - y_bar)**3 * image[y, x] for y in range(h) for x in range(w))
    mu21 = sum((x - x_bar)**2 * (y - y_bar) * image[y, x] for y in range(h) for x in range(w))
    mu12 = sum((x - x_bar) * (y - y_bar)**2 * image[y, x] for y in range(h) for x in range(w))
    mu22 = sum((x - x_bar)**2 * (y - y_bar)**2 * image[y, x] for y in range(h) for x in range(w))

    mu00 = M["m00"]

    # vpq
    v20 = mu20 / (mu00 ** (1 + 2 / 2))
    v02 = mu02 / (mu00 ** (1 + 2 / 2))
    v11 = mu11 / (mu00 ** (1 + 2 / 2))
    v30 = mu30 / (mu00 ** (1 + 3 / 2))
    v03 = mu03 / (mu00 ** (1 + 3 / 2))
    v21 = mu21 / (mu00 ** (1 + 3 / 2))
    v12 = mu12 / (mu00 ** (1 + 3 / 2))
    v22 = mu22 / (mu00 ** (1 + 4 / 2))

    return [v20, v11, v02, v30, v03, v21, v12, v22]

def optic_flow_lk(img_a, img_b, k_size, k_type, sigma=1):
    """Optimized Lucas-Kanade optical flow using matrix operations."""
    Ix = gradient_x(img_a)
    Iy = gradient_y(img_a)
    It = img_b - img_a

    if k_type == 'uniform':
        kernel = np.ones((k_size, k_size)) / (k_size ** 2)
    elif k_type == 'gaussian':
        kernel = cv2.getGaussianKernel(k_size, sigma)
        kernel = kernel @ kernel.T

    Ix2 = cv2.filter2D(Ix * Ix, -1, kernel)
    Iy2 = cv2.filter2D(Iy * Iy, -1, kernel)
    Ixy = cv2.filter2D(Ix * Iy, -1, kernel)
    Ixt = cv2.filter2D(Ix * It, -1, kernel)
    Iyt = cv2.filter2D(Iy * It, -1, kernel)

    determinant = (Ix2 * Iy2 - Ixy ** 2) + 1e-5 
    U = (Iy2 * (-Ixt) - Ixy * (-Iyt)) / determinant
    V = (Ix2 * (-Iyt) - Ixy * (-Ixt)) / determinant

    return U, V

def gradient_x(image):
    """Computes image gradient in X direction. """
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, scale=0.125, delta=0, borderType=cv2.BORDER_DEFAULT)
    return grad_x

def gradient_y(image):
    """Computes image gradient in Y direction."""
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, scale=0.125, delta=0, borderType=cv2.BORDER_DEFAULT)
    return grad_y

def cluster_motion(U, V, n_clusters=3):
    points = np.column_stack((U.flatten(), V.flatten()))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(points)
    return np.histogram(kmeans.labels_, bins=n_clusters, density=True)[0]

def calculate_stride_length(mhi, optical_flow):
    h, w = mhi.shape
    grid_size = 4  
    stride_ratios = []

    for i in range(0, h, h // grid_size):
        for j in range(0, w, w // grid_size):
            region_mhi = mhi[i:i + h // grid_size, j:j + w // grid_size]
            region_flow = optical_flow[i:i + h // grid_size, j:j + w // grid_size]
            
            horizontal_motion = np.sum(np.abs(region_flow[..., 0]))  
            vertical_motion = np.sum(np.abs(region_flow[..., 1]))   

            stride_ratio = horizontal_motion / (vertical_motion + 1e-5) 
            stride_ratios.append(stride_ratio)

    avg_stride_ratio = np.mean(stride_ratios)
    return avg_stride_ratio

def calculate_speed_features(flow_magnitude):
    mean_speed = np.mean(flow_magnitude)
    variance_speed = np.var(flow_magnitude)
    return [mean_speed, variance_speed]

def compute_clustered_motion_histogram(U, V, n_clusters=3):
    flow_vectors = np.stack([U.flatten(), V.flatten()], axis=-1)
    flow_vectors = flow_vectors[np.linalg.norm(flow_vectors, axis=1) > 1e-5]  # Exclude zero flow

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(flow_vectors)

    cluster_histogram, _ = np.histogram(kmeans.labels_, bins=n_clusters, density=True)
    return cluster_histogram

def temporal_motion_features(binary_frames):
    motion_variances = [np.var(frame) for frame in binary_frames]
    max_variance = np.max(motion_variances)
    avg_variance = np.mean(motion_variances)
    return [max_variance, avg_variance]

def extract_jogging_running_features(mhi, optical_flow, binary_frames):
    stride_length = calculate_stride_length(mhi, optical_flow)
    #flow_magni
    speed_features = calculate_speed_features(optical_flow)
    #speed_features = []
    #cluster_features = compute_clustered_motion_histogram(optical_flow[..., 0], optical_flow[..., 1])
    temporal_features = temporal_motion_features(binary_frames)

    # Combine features
    #combined_features = [stride_length] + speed_features + list(cluster_features) + temporal_features
    combined_features = [stride_length] + speed_features + temporal_features
    
    return combined_features

def process_video(video_path, mei_flag=False, optic_flag=False, scale_flag=False, hog_flag=False):
    global THRESHOLD
    cap = cv2.VideoCapture(video_path)
    ret, frame_prev = cap.read()
    binary_frames = []
    flow_features = []

    while ret:
        ret, frame_curr = cap.read()
        if not ret:
            break

        if 'walking' in str(video_path):
            THRESHOLD = 20
        elif 'jogging' in str(video_path):
            THRESHOLD = 30
        elif 'running' in str(video_path):
            THRESHOLD = 50
        binary_frame = get_binary_motion_signal(frame_curr, frame_prev, threshold=THRESHOLD)
        binary_frames.append(binary_frame)

        gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        gray_prev = cv2.GaussianBlur(gray_prev, (5, 5), 1.0)
        gray_curr = cv2.GaussianBlur(gray_curr, (5, 5), 1.0)       

        U, V = optic_flow_lk(gray_prev, gray_curr, k_size=7, k_type='gaussian', sigma=1.5)
        flow_magnitude = np.sqrt(U ** 2 + V ** 2)

        flow_features.append(np.mean(flow_magnitude))

        frame_prev = frame_curr

    # Compute MHI
    mhi = compute_mhi(binary_frames, tau=len(binary_frames) // 5)
    mhi_moments = calculate_moments(mhi)
    combined_features = mhi_moments
    #print(f"Combined_features (MHI) len: {len(combined_features)}")
    combined_features = combined_features + extract_jogging_running_features(mhi, flow_magnitude, binary_frames)

    if optic_flag == True:
        mean_flow = np.mean(flow_features)
        variance_flow = np.var(flow_features)
        optical_flow_features = [mean_flow, variance_flow]
        cluster_features =  cluster_motion(U, V, n_clusters=3)
        #print(cluster_features)
        #combined_features = combined_features + optical_flow_features 
        combined_features = np.concatenate((combined_features, optical_flow_features, cluster_features))

        #print(f"Combined_features (MHI + OF) len: {len(combined_features)}")

    if mei_flag == True:
        mei = compute_mei(binary_frames)
        mei_features = compute_mei_features(mei) 
        combined_features = combined_features + mei_features
        #print(f"Combined_features (MHI + OF + MEI) len: {len(combined_features)}")

    if hog_flag == True:
        hog_features = compute_hog(mhi)
        #print(hog_features.shape[0])
        hog_features_subset = hog_features[:combined_features.shape[0]]
        hog_features_subset = hog_features_subset.reshape(1, -1)

        combined_features = np.concatenate((np.array(combined_features).reshape(1, -1), hog_features_subset))
        #print(f"Combined_features (MHI + HOG) len: {len(combined_features)}")
        #combined_features = combined_features + hog_features_subset

    if scale_flag == True:
        scaler = StandardScaler()
        combined_features = np.array(combined_features).reshape(1, -1)
        combined_features = scaler.fit_transform(combined_features)

    cap.release()
    return mhi, combined_features

def process_all_videos_in_directory(directory_path, mei_flag, optic_flag, scale_flag, hog_flag):
    combined_data = []
    for video_file in os.listdir(directory_path):
        if video_file.endswith('.avi'):
            video_path = os.path.join(directory_path, video_file)
            mhi, combined_features = process_video(video_path, mei_flag=mei_flag, optic_flag=optic_flag, scale_flag=scale_flag, hog_flag=hog_flag)
            combined_data.append((video_file, mhi, combined_features))
            #print(f"Processed {video_file} - Combined Features: {combined_features}")
    return combined_data

def annotate_and_save_video(video_path, output_path, output_image_path, classifier, le, mei_flag, optic_flag,\
                             scale_flag, hog_flag, frame_num=5, save_sample_frames=True):
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    ret, frame_prev = cap.read()
    binary_frames = []

    while ret:
        ret, frame_curr = cap.read()
        if not ret:
            break
        binary_frame = get_binary_motion_signal(frame_curr, frame_prev)
        binary_frames.append(binary_frame)
        frame_prev = frame_curr

    mhi, combined_features = process_video(video_path, mei_flag=mei_flag, optic_flag=optic_flag, scale_flag=scale_flag, hog_flag=hog_flag)    
    combined_features = np.array(combined_features).reshape(1, -1)
    predicted_label = le.inverse_transform(classifier.predict(combined_features))[0]

    # Select exactly 5 random frames
    random_indices = []
    if save_sample_frames and len(binary_frames) >= 5:
        random_indices = random.sample(range(len(binary_frames)), frame_num)

    for i, binary_frame in enumerate(binary_frames):
        frame_color = cv2.cvtColor(binary_frame * 255, cv2.COLOR_GRAY2BGR)
        annotated_frame = cv2.putText(frame_color, f"Action: {predicted_label}", (10, 20),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 255, 0), 1)  # Smaller text and thinner lines
        out.write(annotated_frame)

        if i in random_indices:
            sample_frame_path = f"sample_frame_{os.path.basename(video_path).split('.')[0]}_{i}.png"
            cv2.imwrite(os.path.join(output_image_path, sample_frame_path), annotated_frame)

    cap.release()
    out.release()
    print(f"Annotated video saved at: {output_path}")
    if save_sample_frames and random_indices:
        print(f"Saved sample frames at indices: {random_indices}")

def save_preprocessed_data(filepath, combined_features, labels):
    """
    Save the preprocessed features and labels to a file.
    """
    with open(filepath, 'wb') as f:
        pickle.dump({'features': combined_features, 'labels': labels}, f)
    print(f"Data saved to {filepath}")

def load_preprocessed_data(filepath):
    """
    Load preprocessed features and labels from a file.
    """
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    print(f"Data loaded from {filepath}")
    return data['features'], data['labels']

def get_results(classifier, classifier_2, le,le_2, X_train, y_train, X_test, y_test):
   # Training predictions using cascade logic
    y_train_pred = [cascade_predict(features, classifier, classifier_2, le, le_2) for features in X_train]
    y_train_labels = le.inverse_transform(y_train)
    cm_train = confusion_matrix(y_train_labels, y_train_pred, normalize='true')
    disp_train = ConfusionMatrixDisplay(confusion_matrix=cm_train, display_labels=le.classes_)
    fig_train, ax_train = plt.subplots(figsize=(10, 8))
    disp_train.plot(cmap='Blues', ax=ax_train)
    plt.title("Normalized Confusion Matrix (Training Data)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("confusion_matrix_train.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Validation predictions using cascade logic
    y_test_pred = [cascade_predict(features, classifier, classifier_2, le, le_2) for features in X_test]
    y_test_labels = le.inverse_transform(y_test)
    cm_test = confusion_matrix(y_test_labels, y_test_pred, normalize='true')
    disp_test = ConfusionMatrixDisplay(confusion_matrix=cm_test, display_labels=le.classes_)
    fig_test, ax_test = plt.subplots(figsize=(10, 8))
    disp_test.plot(cmap='Reds', ax=ax_test)
    plt.title("Normalized Confusion Matrix (Validation Data)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("confusion_matrix_validation.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Error rates from validation confusion matrix
    error_rates = 1 - cm_test.diagonal()  # Error rate per class
    plt.figure(figsize=(8, 6))
    plt.bar(le.classes_, error_rates, color='salmon', alpha=0.6)
    plt.xlabel("Activity")
    plt.ylabel("Mean Classification Error Rate")
    plt.title("Classification Error Rates per Activity")
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig("classification_error_rates.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Print test accuracy
    accuracy = accuracy_score(y_test_labels, y_test_pred)
    print(f"Validation Accuracy: {accuracy * 100:.2f}%")


def get_results_og(classifier, le, X_train, y_train, X_test, y_test):
    # Training confusion matrix
    print(X_test.shape)
    y_train_pred = classifier.predict(X_train)
    cm_train = confusion_matrix(y_train, y_train_pred, normalize='true')
    disp_train = ConfusionMatrixDisplay(confusion_matrix=cm_train, display_labels=le.classes_)
    fig_train, ax_train = plt.subplots(figsize=(10, 8))
    disp_train.plot(cmap='Blues', ax=ax_train)
    plt.title("Normalized Confusion Matrix (Training Data)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('./output_images/' + "confusion_matrix_train.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Validation confusion matrix
    y_test_pred = classifier.predict(X_test)
    cm_test = confusion_matrix(y_test, y_test_pred, normalize='true')
    disp_test = ConfusionMatrixDisplay(confusion_matrix=cm_test, display_labels=le.classes_)
    fig_test, ax_test = plt.subplots(figsize=(10, 8))
    disp_test.plot(cmap='Reds', ax=ax_test)
    plt.title("Normalized Confusion Matrix (Validation Data)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('./output_images/' + "confusion_matrix_validation.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Error rates from validation confusion matrix
    error_rates = 1 - cm_test.diagonal()  
    plt.figure(figsize=(8, 6))
    plt.bar(le.classes_, error_rates, color='salmon', alpha=0.6)
    plt.xlabel("Activity")
    plt.ylabel("Mean Classification Error Rate")
    plt.title("Classification Error Rates per Activity")
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig('./output_images/' + "classification_error_rates.png", dpi=300, bbox_inches='tight')
    plt.show()

    accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Validation Accuracy: {accuracy * 100:.2f}%")

    return

def cascade_predict(features, classifier, classifier_2, le, le_2):
    #print(features.shape)
    features = features.flatten()
    primary_prediction = classifier.predict([features])[0]
    primary_label = le.inverse_transform([primary_prediction])[0]

    if primary_label in ["jogging", "running"]: 
        secondary_prediction = classifier_2.predict([features])[0]
        secondary_label = le_2.inverse_transform([secondary_prediction])[0]
        return secondary_label
    else:
        return primary_label

def main():

    warnings.filterwarnings("ignore")
    activity_directories = ['walking', 'running', 'jogging', 'boxing', 'handclapping', 'handwaving']
    mhis = []
    labels = []
    combined_features = []
    mei_flag = False
    optic_flag = True
    scale_flag = False
    hog_flag = True
    output_video_dir = './annotated_videos'
    output_image_dir = './output_images'
    videos_per_activity = 2

    annotate_flag = True
    process_flag = False
    test_flag = False

    directory_path = '/Users/malimran/Desktop/'

    preprocessed_data_path = './data.pkl'

    if os.path.exists(preprocessed_data_path):
        combined_features, labels = load_preprocessed_data(preprocessed_data_path)
    else:
        print(f"Begin processing videos... mei_flag= {mei_flag}, optic_flag= {optic_flag}, scale_flag= {scale_flag},hog_flag= {hog_flag}")

        for activity_dir in activity_directories:
            activity_label = os.path.basename(activity_dir)
            if DEBUG:
                print(f"Starting on dir {activity_label}")
            activity_dir_path = os.path.join(directory_path, activity_dir) 
            #print(activity_dir_path)   

            video_data = process_all_videos_in_directory(activity_dir_path, mei_flag=mei_flag, optic_flag=optic_flag, scale_flag=scale_flag, hog_flag=hog_flag)
            for video_file, mhi, features in video_data:
                combined_features.append(features)
                labels.append(activity_label)

        save_preprocessed_data(preprocessed_data_path, combined_features, labels)

    if DEBUG:
        print(f"Training Classifier....")

    X = np.array(combined_features)
    #X = combined_features
    #print(labels[:10])
    le = LabelEncoder()
    y = le.fit_transform(labels)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train = np.reshape(X_train, (X_train.shape[0], -1))
    X_test = np.reshape(X_test, (X_test.shape[0], -1))
    print(X_train.shape)
    if os.path.exists('./model.pkl'):
        with open('./model_1.pkl', 'rb') as file:
            classifier = pickle.load(file)
            if os.path.exists('./model_2.pkl'):
                with open('./model_2.pkl', 'rb') as file:
                    classifier_2 = pickle.load(file)

    else:
        print("Model file does not exist.")
        classifier = SVC(gamma=0.01, C=1.0)
        classifier.fit(X_train, y_train)
        pickle.dump(classifier, open('model_1.pkl', 'wb'))

        # classifier_2 = SVC(gamma=0.1, C=0.75)
        # print(y_train[:10])
        # jogging_running_indices = [
        #     i for i, label in enumerate(y_train)
        #     if label == 2 or label == 1
        # ]
        # print(len(y_train))
        # X_2 = X_train[jogging_running_indices]
        # y_secondary = y_train[jogging_running_indices]
        # print(len(X_2))
        # le_2 = LabelEncoder()
        # y_2 = le_2.fit_transform(y_secondary)

        # X_train_2, X_test_2, y_train_2, y_test_2 = train_test_split(
        #     X_2, y_2, test_size=0.2, stratify=y_2, random_state=42
        # )
        # print(len(X_train_2))
        # classifier_2.fit(X_train_2, y_train_2)
        # pickle.dump(classifier, open('model_2.pkl', 'wb'))

    if annotate_flag == True:
        print(f"Annotating videos...")

        for activity_dir in activity_directories:
            activity_dir = os.path.join(directory_path, activity_dir)
            activity_label = os.path.basename(activity_dir)
            video_files = [f for f in os.listdir(activity_dir) if f.endswith('.avi')]
            
            # Randomly select 1-2 videos per activity
            selected_videos = random.sample(video_files, min(len(video_files), videos_per_activity))
            
            for video_file in selected_videos:
                video_path = os.path.join(activity_dir, video_file)
                output_video_path = os.path.join(output_video_dir, f"annotated_{video_file}")
                annotate_and_save_video(video_path, output_video_path, output_image_dir, classifier, le, mei_flag, optic_flag, scale_flag, hog_flag, frame_num=10)

        print("Annotation and saving completed. Check 'annotated_videos' directory.")

    get_results_og(classifier, le, X_train, y_train, X_test, y_test)
    #get_results(classifier, classifier_2, le,le_2, X_train, y_train, X_test, y_test)

    # y_pred_cascade = [cascade_predict(features, classifier, classifier_2, le, le_2) for features in X_test]
    # y_test_labels = le.inverse_transform(y_test)

    # # Evaluate
    # accuracy = accuracy_score(y_test_labels, y_pred_cascade)
    # print(f"Cascade Model Accuracy: {accuracy * 100:.2f}%")
    # print(classification_report(y_test_labels, y_pred_cascade))

if __name__ == "__main__":
    main()