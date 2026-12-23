"""Download the Hillstrom e-mail test (4 MB) into data/ and check that it is the expected file.

  python -m scripts.download_hillstrom
"""
import hashlib
import urllib.request

from uplift.hillstrom import PATH

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"


def main() -> None:
    if PATH.exists() and hashlib.sha256(PATH.read_bytes()).hexdigest() == SHA256:
        print(f"Already downloaded: {PATH}")
        return
    print("Downloading 4 MB. The server can be slow, so this may take a few minutes.")
    with urllib.request.urlopen(URL, timeout=120) as response:
        content = response.read()
    found = hashlib.sha256(content).hexdigest()
    if found != SHA256:
        raise SystemExit(f"The file has changed: expected SHA-256 {SHA256}, got {found}. Nothing was saved.")
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_bytes(content)
    print(f"Saved {PATH}")


if __name__ == "__main__":
    main()
