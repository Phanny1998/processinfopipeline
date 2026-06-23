import os
import glob
import math

# --- CONFIGURATION ---
INPUT_LIST = "dataset_uniform.txt"
RESULTS_DIR = "results/detailed"            # current (non-579) tree
CHECK_PATTERN = "validation_FA2_{}_*.csv"   # matches train_FA.py output

def main():
    print("=== STARTING RESCUE MISSION ===")
    
    # 1. Read the Master List
    if not os.path.exists(INPUT_LIST):
        print(f"ERROR: Could not find {INPUT_LIST}")
        return

    with open(INPUT_LIST, 'r', encoding='utf-8-sig') as f:
        all_datasets = [line.strip() for line in f if line.strip()]
    
    print(f"Total datasets in {INPUT_LIST}: {len(all_datasets)}")

    # 2. Check for Finished Work
    remaining_datasets = []
    finished_count = 0

    for filename in all_datasets:
        # dataset_ref usually removes .csv extension
        dataset_ref = os.path.splitext(filename)[0]
        
        # Search for the result file
        search_pattern = os.path.join(RESULTS_DIR, CHECK_PATTERN.format(dataset_ref))
        found_files = glob.glob(search_pattern)
        
        if len(found_files) > 0:
            # We found a result file!
            finished_count += 1
            # print(f"  [DONE] {filename}") # Uncomment to see finished ones
        else:
            # No result found, add to TODO list
            remaining_datasets.append(filename)
            # print(f"  [TODO] {filename}")

    print("-" * 30)
    print(f"Finished:  {finished_count}")
    print(f"Remaining: {len(remaining_datasets)}")
    print("-" * 30)

    if len(remaining_datasets) == 0:
        print("🎉 CONGRATULATIONS! All datasets are finished!")
        return

    # 3. Create Split Lists for Parallel Processing
    # We split the remaining work into 3 parts
    n_splits = 6
    chunk_size = math.ceil(len(remaining_datasets) / n_splits)
    
    for i in range(n_splits):
        start = i * chunk_size
        end = start + chunk_size
        chunk = remaining_datasets[start:end]
        
        output_file = f"list_{i+1}.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in chunk:
                f.write(f"{item}\n")
        
        print(f"Created '{output_file}' with {len(chunk)} datasets.")

    print("\n=== NEXT STEPS ===")
    print("1. Create 6 copies of 'run_selected.bat' named run_1.bat, run_2.bat, run_3.bat")
    print("2. Edit run_1.bat to loop over 'list_1.txt', run_2 over 'list_2.txt', etc.")
    print("3. Set RUN_DIRECT=0 and RUN_FA2=1 in all of them.")
    print("4. Run them in 6 separate terminals.")

if __name__ == "__main__":
    main()