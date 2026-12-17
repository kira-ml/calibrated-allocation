"""Download/cache raw data and rebuild the point-in-time panel."""

from calibrated_allocation.data import build_dataset

if __name__ == "__main__":
    data = build_dataset(force_download=True)
    print("Built panel:", data["X"].shape, "months", len(data["dates"]))
    print("Universe:", ", ".join(data["universe"]))
