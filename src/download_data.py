from pathlib import Path
from urllib.request import urlopen


DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Telco-Customer-Churn.csv"


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATA_URL, timeout=30) as response:
        DATA_PATH.write_bytes(response.read())
    print(f"Downloaded {DATA_PATH}")


if __name__ == "__main__":
    main()
