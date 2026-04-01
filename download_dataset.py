import kaggle
import os
from kaggle.api.kaggle_api_extended import KaggleApi
from requests.exceptions import HTTPError

def download_lidc_dataset():
    # Both previous LIDC datasets were removed/made private by their authors (404 Error).
    # We are switching to a highly reliable, 100% public Chest CT-Scan dataset.
    # This does not require you to click "Accept Rules" on the website.
    dataset_slug = 'mohamedhanyyy/chest-ctscan-images'
    
    download_path = os.path.join(os.path.dirname(__file__), 'Lung_CT_Dataset')
    
    print(f"Authenticating with Kaggle and downloading {dataset_slug}...")
    
    try:
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(dataset_slug, path=download_path, unzip=True)
        print(f"Download and extraction complete! Files are saved in: {download_path}")
    except HTTPError as e:
        if e.response.status_code == 403:
            print(f"\n[ERROR] 403 Forbidden. You must visit https://www.kaggle.com/datasets/{dataset_slug} in your browser and click 'Accept Rules' before downloading via the API.")
            print("If the page says 404 Not Found, the dataset has been deleted. Please change 'dataset_slug' in the script to a different public dataset.")
        else:
            print(f"\n[ERROR] An HTTP error occurred: {e}")

if __name__ == "__main__":
    download_lidc_dataset()