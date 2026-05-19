"""
Download models from Google Drive
Run: python scripts/download_from_drive.py
"""

import os
import gdown
import zipfile
import requests
from pathlib import Path

class GoogleDriveDownloader:
    """Download models from Google Drive"""
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)
        
    def download_file(self, file_id, output_name):
        """Download a single file using file ID"""
        
        output_path = os.path.join(self.models_dir, output_name)
        
        # Check if already exists
        if os.path.exists(output_path):
            print(f"⚠️ {output_name} already exists. Skipping...")
            return True
        
        print(f"📥 Downloading {output_name}...")
        
        try:
            # Using gdown (handles large files well)
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, output_path, quiet=False)
            
            # Verify download
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path) / 1024 / 1024
                print(f"✅ Downloaded {output_name} ({file_size:.1f} MB)")
                return True
            else:
                print(f"❌ Failed to download {output_name}")
                return False
                
        except Exception as e:
            print(f"❌ Error downloading {output_name}: {e}")
            return False
    
    def download_folder(self, folder_id):
        """Download entire folder using folder ID"""
        
        print(f"📥 Downloading entire folder: {folder_id}")
        
        # gdown can download entire folders
        url = f"https://drive.google.com/drive/folders/{folder_id}"
        gdown.download_folder(url, output=self.models_dir, quiet=False)
        
        print(f"✅ Folder downloaded to {self.models_dir}")
        return True
    
    def download_with_direct_link(self, direct_url, output_name):
        """Download using direct download link (alternative method)"""
        
        output_path = os.path.join(self.models_dir, output_name)
        
        print(f"📥 Downloading {output_name}...")
        
        response = requests.get(direct_url, stream=True)
        
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            file_size = os.path.getsize(output_path) / 1024 / 1024
            print(f"✅ Downloaded {output_name} ({file_size:.1f} MB)")
            return True
        else:
            print(f"❌ Failed to download {output_name}. Status: {response.status_code}")
            return False


# Configuration 
CLV_MODEL_ID = "https://drive.google.com/file/d/1NqZBlMqs-jJClGZyNUbR-Ci01a6DFdkD/view?usp=sharing"  # best_clv_model.pkl
CHURN_MODEL_ID = "https://drive.google.com/file/d/1EOXbDuqS4ucLAtkznC_nTQRkMowUC7T5/view?usp=drive_link"  # best_churn_model.pkl
SCALER_ID = "https://drive.google.com/file/d/1KYVuSgTGLfRM_hzWXfzmrZUg-oMjKuZx/view?usp=drive_link"  # scaler.pkl



FOLDER_ID = "https://drive.google.com/drive/folders/1tM-3gdT_RAOWoGobVO5iUv-lyNntnqIo?usp=sharing"  



def download_individual_files():
    """Download each model file individually"""
    
    downloader = GoogleDriveDownloader()
    
    print("="*60)
    print("📥 DOWNLOADING MODELS FROM GOOGLE DRIVE")
    print("="*60)
    
    # Download each file
    files = [
        (CLV_MODEL_ID, "best_clv_model.pkl"),
        (CHURN_MODEL_ID, "best_churn_model.pkl"),
        (SCALER_ID, "scaler.pkl"),
    
    ]
    
    success_count = 0
    for file_id, filename in files:
        if downloader.download_file(file_id, filename):
            success_count += 1
    
    print(f"\n✅ Downloaded {success_count}/{len(files)} files")
    return success_count == len(files)


def download_folder():
    """Download entire folder at once"""
    
    downloader = GoogleDriveDownloader()
    return downloader.download_folder(FOLDER_ID)


def verify_downloads():
    """Verify all models were downloaded correctly"""
    
    required_files = [
        "best_clv_model.pkl",
        "best_churn_model.pkl",
        "scaler.pkl",
        
    ]
    
    print("\n🔍 Verifying downloads...")
    
    all_exist = True
    for filename in required_files:
        filepath = os.path.join("models", filename)
        if os.path.exists(filepath):
            size_mb = os.path.getsize(filepath) / 1024 / 1024
            print(f"  ✅ {filename} ({size_mb:.1f} MB)")
        else:
            print(f"  ❌ {filename} - MISSING!")
            all_exist = False
    
    return all_exist


if __name__ == "__main__":
    # Install required package if not present
    try:
        import gdown
    except ImportError:
        print("📦 Installing gdown...")
        os.system("pip install gdown")
        import gdown
    
    # Choose download method
    print("\n" + "="*60)
    print("CHOOSE DOWNLOAD METHOD:")
    print("="*60)
    print("1. Download individual files (using file IDs)")
    print("2. Download entire folder (using folder ID)")
    print("3. Download using direct links")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == "1":
        success = download_individual_files()
    elif choice == "2":
        success = download_folder()
    else:
        print("Please configure direct links in the script")
        success = False
    
    if success:
        verify_downloads()
        
        print("\n" + "="*60)
        print("✅ MODELS READY TO USE!")
        print("="*60)
        print("You can now run the prediction script:")
        print("  python scripts/predict_with_drive_models.py")
    else:
        print("\n⚠️ Some downloads failed. Please check your file IDs.")