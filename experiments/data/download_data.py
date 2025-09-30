import requests
import zipfile
import os
from tqdm import tqdm

#####
#####   Run this script to download the used datasets from Dropbox.
#####


url = 'https://www.dropbox.com/scl/fi/my22ethzqcasigswwzyp1/nam-train_vis_reg.zip?rlkey=4nhncxwc7k9sig5kybw6l4cwn&st=2imlz0sg&dl=1'
output_zip_path = 'dataset.zip'
script_dir = os.path.dirname(os.path.abspath(__file__))
extract_folder = script_dir

print(f"Downloading from {url}...")
response = requests.get(url, stream=True)
response.raise_for_status() 

total_size = int(response.headers.get('content-length', 0))
block_size = 1024
progress_bar = tqdm(total=total_size, unit='iB', unit_scale=True)

with open(output_zip_path, 'wb') as file:
    for data in response.iter_content(block_size):
        progress_bar.update(len(data))
        file.write(data)
progress_bar.close()
print("Download complete.")

print(f"Extracting {output_zip_path} to {extract_folder}...")
with zipfile.ZipFile(output_zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_folder)
print("Extraction complete.")

os.remove(output_zip_path)
print(f"Removed temporary file: {output_zip_path}")