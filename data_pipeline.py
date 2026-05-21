import os
import glob
import cv2
import numpy as np
import scipy.signal as signal
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import mediapipe as mp

class DataTrackPreprocessor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
        
        # Outer + Inner Lip Landmarks 
        self.LIP_INDICES = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 418, 312, 311, 310, 13, 82, 81, 80, 191
        ]

    def apply_causal_lpf(self, waveform, sample_rate, cutoff=2000.0):
        """Applies an IIR Butterworth low-pass filter."""
        nyquist = 0.5 * sample_rate
        normal_cutoff = cutoff / nyquist
        b, a = signal.butter(N=5, Wn=normal_cutoff, btype='low', analog=False)
        filtered = signal.lfilter(b, a, waveform.numpy())
        return torch.tensor(filtered, dtype=torch.float32)

    def extract_normalized_lips(self, video_path):
        """Parses video frames to extract centered, distance-scaled lip landmarks."""
        cap = cv2.VideoCapture(video_path)
        features = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
                
                # Spatial Translation: Center mouth coordinate space at origin (0,0,0)
                center = (coords[61] + coords[291]) / 2.0
                # Scale Invariance: Compute width to normalize camera depth variance
                width = np.linalg.norm(coords[291] - coords[61]) + 1e-6
                
                normalized_lips = (coords[self.LIP_INDICES] - center) / width
                features.append(normalized_lips.flatten())
            else:
                # Append safe zero-padding if frame tracking breaks
                features.append(np.zeros(len(self.LIP_INDICES) * 3))
                
        cap.release()
        return torch.tensor(np.array(features), dtype=torch.float32)

# Dataset Infra
class LRS3CausalDataset(Dataset):
    def __init__(self, data_dir):
        # Look for downloaded .mp4 video files
        self.video_paths = glob.glob(os.path.join(data_dir, "**/*.mp4"), recursive=True)
        self.processor = DataTrackPreprocessor()
        
    def __len__(self):
        return len(self.video_paths)
        
    def __getitem__(self, idx):
        v_path = self.video_paths[idx]
        
        # 1. Load Ground Truth clean audio and resample to standard 16kHz
        clean_waveform, sr = torchaudio.load(v_path)
        if sr != 16000:
            clean_waveform = torchaudio.functional.resample(clean_waveform, sr, 16000)
            
        # 2. Extract muffled audio using filter
        muffled_waveform = self.processor.apply_causal_lpf(clean_waveform, sample_rate=16000)
        
        # 3. Process video for visual features [Frames, 120]
        visual_features = self.processor.extract_normalized_lips(v_path)
        
        return {
            "clean_audio": clean_waveform.squeeze(0),    # Target label (y)
            "muffled_audio": muffled_waveform.squeeze(0),# Input Audio feature (x_audio)
            "visual_features": visual_features           # Input Visual feature (x_visual)
        }
#data loader
def causal_collate_fn(batch):
    """Pads variable length audio/video sequences dynamically per batch."""
    clean_audios = [item["clean_audio"] for item in batch]
    muffled_audios = [item["muffled_audio"] for item in batch]
    visual_features = [item["visual_features"] for item in batch]
    
    # Pad audio waveforms to the longest sample length in the batch
    padded_clean = torch.nn.utils.rnn.pad_sequence(clean_audios, batch_first=True)
    padded_muffled = torch.nn.utils.rnn.pad_sequence(muffled_audios, batch_first=True)
    
    # Pad visual tracking landmarks matrices
    padded_visual = torch.nn.utils.rnn.pad_sequence(visual_features, batch_first=True)
    
    return {
        "clean_audio": padded_clean,
        "muffled_audio": padded_muffled,
        "visual_features": padded_visual
    }

if __name__ == "__main__":
    # Point to downloaded dataset directory
    DATA_PATH = "./data/raw/lrs3_test"
    
    print("Starting Data Track Dataset Pipeline...")
    dataset = LRS3CausalDataset(data_dir=DATA_PATH)
    
    if len(dataset) == 0:
        print(f"Error: No video files found in {DATA_PATH}. Ensure download completed successfully.")
    else:
        print(f"Success! Detected {len(dataset)} evaluation file segments.")
        
        # Initialize DataLoader with collater
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=causal_collate_fn)
        
        # validation
        print("Testing DataLoader batch compilation...")
        for batch in dataloader:
            print("\n=== CHECKLIST PASSED ===")
            print(f"Clean Audio Target Array Shape [Batch, Samples]:       {batch['clean_audio'].shape}")
            print(f"Muffled Audio Input Feature Shape [Batch, Samples]:   {batch['muffled_audio'].shape}")
            print(f"Visual Feature Mouth Landmarks Shape [Batch, Frames, 120]: {batch['visual_features'].shape}")
            break
