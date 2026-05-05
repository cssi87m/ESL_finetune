"""
Convert CSV files to JSON format for training

Usage:
    python preprocessing/convert_csv_to_json.py
"""

import pandas as pd
import json
import os
import sys
import ast
from tqdm import tqdm
import argparse

sys.path.append('/home/user06/sondinh2')


def parse_audio_path(path_str):
    """Parse audio path that might be string or list"""
    if pd.isna(path_str):
        return []

    if isinstance(path_str, list):
        return path_str

    if isinstance(path_str, str):
        try:
            parsed = ast.literal_eval(path_str)
            if isinstance(parsed, list):
                return parsed
            else:
                return [str(parsed)]
        except:
            return [path_str]

    return [str(path_str)]


def find_column(df, candidates):
    """Find first matching column from candidates list"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def convert_candidate_to_json(candidate_id, group_df, audio_col, question_type_col):
    """Convert candidate data to JSON format"""
    texts = group_df['text'].tolist()

    # Collect audio paths
    audio_paths = []
    if audio_col and audio_col in group_df.columns:
        for path_str in group_df[audio_col]:
            parsed = parse_audio_path(path_str)
            audio_paths.extend(parsed)

    # Get score
    score = float(group_df['score'].iloc[0])

    # Get question types
    question_types = []
    if question_type_col and question_type_col in group_df.columns:
        for qt in group_df[question_type_col]:
            if pd.notna(qt):
                try:
                    question_types.append(int(qt))
                except:
                    question_types.append(1)
            else:
                question_types.append(1)
    else:
        question_types = [1] * len(texts)

    # Get split
    split = group_df['split'].iloc[0]

    return {
        "candidate_id": str(candidate_id),
        "text": texts,
        "audio_path": audio_paths,
        "absolute_paths": audio_paths,
        "score": score,
        "question_type": question_types,
        "split": split
    }


def main():
    parser = argparse.ArgumentParser(description='Convert CSV to JSON')
    parser.add_argument('--train_path', type=str,
                        default='/home/user06/data/Speaking_VSTEP/Label/final_data/Candidate/balanced_vstep_dataset.csv',
                        help='Path to training CSV')
    parser.add_argument('--val_path', type=str,
                        default='/home/user06/data/Speaking_VSTEP/Label/final_data/Candidate/val_speaking_data.csv',
                        help='Path to validation CSV')
    parser.add_argument('--test_path', type=str,
                        default='/home/user06/data/Speaking_VSTEP/Label/final_data/Candidate/test_speaking_data.csv',
                        help='Path to test CSV')
    parser.add_argument('--output_dir', type=str,
                        default='/home/user06/data/Speaking_VSTEP/Label/data_groupby_candidateID',
                        help='Output directory for JSON files')

    args = parser.parse_args()

    # Check if files exist
    print("Checking input files...")
    for name, path in [('Train', args.train_path), ('Val', args.val_path), ('Test', args.test_path)]:
        if os.path.exists(path):
            print(f"  ✓ {name}: {path}")
        else:
            print(f"  ✗ {name}: NOT FOUND - {path}")
            return

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}")

    # Load data
    print("\nLoading CSV files...")
    train_df = pd.read_csv(args.train_path)
    val_df = pd.read_csv(args.val_path)
    test_df = pd.read_csv(args.test_path)

    print(f"  Train: {len(train_df)} rows")
    print(f"  Val: {len(val_df)} rows")
    print(f"  Test: {len(test_df)} rows")

    # Add split column
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'

    # Combine
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    print(f"  Combined: {len(all_df)} rows")

    # Find columns
    candidate_col = find_column(all_df, ['Candidate_ID', 'candidate_id', 'CandidateID'])
    question_type_col = find_column(all_df, ['Question_Type', 'question_type', 'QuestionType'])
    audio_col = find_column(all_df, ['absolute_paths', 'absolute_path', 'audio_path', 'audio'])

    print(f"\nUsing columns:")
    print(f"  Candidate ID: {candidate_col}")
    print(f"  Question Type: {question_type_col if question_type_col else 'Not found'}")
    print(f"  Audio Path: {audio_col if audio_col else 'Not found'}")

    if not candidate_col:
        print("\n❌ ERROR: Cannot find Candidate_ID column!")
        return

    # Group by candidate
    print(f"\nGrouping by candidate...")
    grouped = all_df.groupby(candidate_col)
    print(f"  Total candidates: {len(grouped)}")

    # Convert and save
    print(f"\nConverting and saving JSON files...\n")

    success_count = 0
    error_count = 0
    split_counts = {'train': 0, 'val': 0, 'test': 0}

    for candidate_id, group_df in tqdm(grouped, desc="Processing"):
        try:
            json_obj = convert_candidate_to_json(candidate_id, group_df, audio_col, question_type_col)

            # Create safe filename
            safe_id = str(candidate_id).replace('/', '_').replace('\\', '_')
            output_path = os.path.join(args.output_dir, f"{safe_id}.json")

            # Save
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(json_obj, f, ensure_ascii=False, indent=2)

            success_count += 1
            split_counts[json_obj['split']] += 1

        except Exception as e:
            print(f"\nError processing {candidate_id}: {e}")
            error_count += 1

    # Summary
    print(f"\n{'='*60}")
    print(f"Conversion Complete!")
    print(f"{'='*60}")
    print(f"Success: {success_count}/{len(grouped)}")
    print(f"Errors: {error_count}/{len(grouped)}")
    print(f"\nBy split:")
    print(f"  Train: {split_counts['train']} files")
    print(f"  Val: {split_counts['val']} files")
    print(f"  Test: {split_counts['test']} files")
    print(f"\nOutput directory: {args.output_dir}")
    print(f"{'='*60}")

    # Verify
    import glob
    json_files = glob.glob(f"{args.output_dir}/*.json")
    print(f"\n✓ Created {len(json_files)} JSON files")

    if len(json_files) > 0:
        print(f"\nSample: {json_files[0]}")
        with open(json_files[0], 'r') as f:
            sample = json.load(f)
        print(f"  Candidate ID: {sample['candidate_id']}")
        print(f"  Num texts: {len(sample['text'])}")
        print(f"  Num audio: {len(sample['audio_path'])}")
        print(f"  Score: {sample['score']}")
        print(f"  Split: {sample['split']}")

    print(f"\n✓ Ready for training!")
    print(f"\nNext steps:")
    print(f"  1. python preprocessing/verify_setup.py")
    print(f"  2. python preprocessing/precompute_audio_features.py")
    print(f"  3. bash stage_1/run_stage1.sh")


if __name__ == "__main__":
    main()
