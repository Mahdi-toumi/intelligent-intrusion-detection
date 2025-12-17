import os
import requests
import zipfile
import io

def download_unsw_nb15(output_dir):
    """
    Download UNSW-NB15 dataset from a GitHub mirror.
    Source: https://github.com/ushukkla/nospammers
    """
    base_url = "https://raw.githubusercontent.com/ushukkla/nospammers/master/"
    files = [
        "UNSW_NB15_training-set.csv",
        "UNSW_NB15_testing-set.csv"
    ]
    
    for file_name in files:
        url = base_url + file_name
        output_path = os.path.join(output_dir, file_name)
        
        if os.path.exists(output_path):
            print(f"{file_name} already exists.")
            continue
            
        print(f"Downloading {file_name} from {url}...")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            with open(output_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Downloaded {file_name}.")
            
        except Exception as e:
            print(f"Error downloading {file_name}: {e}")
            print("Please manually download the files.")

if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "raw")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Check if files already exist
    if os.path.exists(os.path.join(output_dir, 'UNSW_NB15_training-set.csv')) and \
       os.path.exists(os.path.join(output_dir, 'UNSW_NB15_testing-set.csv')):
        print("Dataset files already exist.")
    else:
        download_unsw_nb15(output_dir)
