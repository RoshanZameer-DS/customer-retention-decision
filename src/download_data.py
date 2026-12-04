"""Download the churn dataset from Hugging Face (CC-BY-4.0) into data/raw/."""
import pathlib
import urllib.request

URL = "https://huggingface.co/datasets/scikit-learn/churn-prediction/resolve/main/dataset.csv"
dest = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
dest.mkdir(parents=True, exist_ok=True)
urllib.request.urlretrieve(URL, dest / "dataset.csv")
print("saved", dest / "dataset.csv")
