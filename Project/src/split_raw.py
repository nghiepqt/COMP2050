import os

def split_large_csv(input_csv_path, output_dir, num_parts=15):
    """
    Splits a large CSV file into a specified number of smaller equal-sized files.
    Uses Python file streaming to avoid memory overhead.
    This is implemented by AI
    """
    if not os.path.exists(input_csv_path):
        raise FileNotFoundError(f"[!] Input CSV file not found at: {input_csv_path}")
        
    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Analyzing file size and splitting '{input_csv_path}' into {num_parts} parts...")
    
    # 1. Count total lines (excluding header)
    total_lines = 0
    with open(input_csv_path, 'r', encoding='utf-8') as f:
        # Read header
        header = f.readline()
        for _ in f:
            total_lines += 1
            
    print(f"[+] Total samples found: {total_lines}")
    
    # Calculate lines per split (last split gets the remainder)
    lines_per_split = total_lines // num_parts
    print(f"[*] Each part will contain approximately {lines_per_split} samples.")
    
    # 2. Write to split files
    with open(input_csv_path, 'r', encoding='utf-8') as f_in:
        # Skip header in input
        f_in.readline()
        
        current_part = 1
        current_line_count = 0
        f_out = None
        
        try:
            for line in f_in:
                # Open a new file if we are at the beginning of a split
                if f_out is None:
                    part_filename = f"CICFlowMeter_out_part_{current_part}.csv"
                    part_path = os.path.join(output_dir, part_filename)
                    f_out = open(part_path, 'w', encoding='utf-8')
                    f_out.write(header) # Write header
                    print(f"[*] Writing to {part_filename}...")
                
                # Write current line
                f_out.write(line)
                current_line_count += 1
                
                # Close file and move to next part if limit reached (except for the last part)
                if current_line_count >= lines_per_split and current_part < num_parts:
                    f_out.close()
                    f_out = None
                    current_part += 1
                    current_line_count = 0
                    
            # Close the last file
            if f_out is not None:
                f_out.close()
                
            print(f"\n[+] Successfully split CSV into {num_parts} files at: {output_dir}")
            
        except Exception as e:
            if f_out is not None:
                f_out.close()
            print(f"[!] Error splitting file: {e}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_file = os.path.join(base_dir, "dataset", "CICFlowMeter_out.csv")
    split_dir = os.path.join(base_dir, "dataset", "split")
    
    split_large_csv(raw_file, split_dir, num_parts=15)
