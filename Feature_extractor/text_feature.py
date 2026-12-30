import argparse

import torch

from utils.inputs import output_dir, read_cases


def main():
    parser = argparse.ArgumentParser(description="Encode standardized pathology reports.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model", required=True, help="Local ClinicalBERT directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    frame = read_cases(args.csv, ("id", "GT_Standardized_Report"))
    if frame.GT_Standardized_Report.str.strip().eq("").any():
        raise ValueError("Missing pathology report.")
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model, local_files_only=True).to(device).eval()
    destination = output_dir(args.output)
    with torch.inference_mode():
        for key, report in zip(frame.id, frame.GT_Standardized_Report):
            inputs = tokenizer(report, return_tensors="pt", truncation=True, max_length=512)
            cls = model(**inputs.to(device)).last_hidden_state[:, 0, :]
            if cls.shape != (1, 768):
                raise ValueError("Expected a 768-dimensional CLS embedding.")
            torch.save(cls.cpu(), destination / f"{key}.pt")
    print(f"Encoded {len(frame)} reports.")


if __name__ == "__main__":
    main()
