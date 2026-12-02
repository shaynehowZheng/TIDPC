import pandas as pd
import numpy as np
import os
drug_name = "20-Hydroxydihydrorankinidine"  # You need to specify this

def process_mash_deg_analysis(drug_name):
    """
    Process MASH DEG analysis by combining data from Excel file and significant genes CSV
    
    Parameters:
    drug_name (str): Name of the drug for file naming
    """
    
    # Step 1: Read the MASH_DEG.xlsx file
    mash_file_path = "datasets/MASH_DEG.xlsx"
    
    try:
        # Read the SomaScan assay sheet
        mash_data = pd.read_excel(mash_file_path, sheet_name="SomaScan assay")
        print(f"Successfully loaded MASH data with {len(mash_data)} rows")
        
    except FileNotFoundError:
        print(f"Error: Could not find file {mash_file_path}")
        return
    except Exception as e:
        print(f"Error reading MASH file: {e}")
        return
    
    # Step 2: Read the significant genes CSV file
    significant_genes_path = f"scripts/results/{drug_name}/{drug_name}_significant_genes.csv"
    
    try:
        significant_genes = pd.read_csv(significant_genes_path)
        significant_genes = significant_genes[significant_genes['significant'] == True]

        print(f"Successfully loaded significant genes data with {len(significant_genes)} rows")
        print("Significant genes columns:", list(significant_genes.columns))
        
    except FileNotFoundError:
        print(f"Error: Could not find file {significant_genes_path}")
        return
    except Exception as e:
        print(f"Error reading significant genes file: {e}")
        return
    
    # Step 3: Process the data for each Gene Symbol in significant_genes
    results = []
    
    for _, gene_row in significant_genes.iterrows():
        gene_symbol = gene_row['Gene Symbol']
        
        # Find matching gene in MASH data
        # Look for the gene in the 'Gene' column of MASH data
        mash_matches = mash_data[mash_data['Gene'] == gene_symbol]
        
        if len(mash_matches) > 0:
            # If multiple matches, take the first one (or you could aggregate)
            mash_row = mash_matches.iloc[0]
            
            # Calculate log2FC_mean (equals effect_size from MASH data)
            log2FC_mean = mash_row['effect_size']
            
            # Calculate log10_p (-log10 of p_value from MASH data)
            p_value = mash_row['p_value']
            log10_p = -np.log10(p_value) if p_value > 0 else np.inf
            
            # Determine UpDown regulation
            if log2FC_mean > 0:
                updown = "up-regulated"
            else:
                updown = "down-regulated"
            
            # Create result row
            result_row = {
                'Gene Symbol': gene_symbol,
                'log2FC_mean': log2FC_mean,
                'log10_p': log10_p,
                'UpDown': updown,
                'original_p_value': p_value,  # Keep for reference
                'effect_size': log2FC_mean,   # Keep for reference
            }
            
            results.append(result_row)
            
        else:
            pass
            # print(f"Warning: Gene {gene_symbol} not found in MASH data")
    
    # Step 4: Create results DataFrame and save
    if results:
        results_df = pd.DataFrame(results)
        
        # Create output directory if it doesn't exist
        output_dir = f"scripts/results/{drug_name}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save results
        output_deg_path = os.path.join(output_dir, f"{drug_name}_MASH_DEGs.csv")
        results_df.to_csv(output_deg_path, index=False)
        
        print(f"\nResults saved to: {output_deg_path}")
        print(f"Processed {len(results_df)} genes successfully")
        
        # Display summary statistics
        print(f"\nSummary:")
        print(f"Total genes processed: {len(results_df)}")
        print(f"Up-regulated genes: {len(results_df[results_df['UpDown'] == 'up-regulated'])}")
        print(f"Down-regulated genes: {len(results_df[results_df['UpDown'] == 'down-regulated'])}")
        
        # Display first few rows
        print(f"\nFirst 5 rows of results:")
        print(results_df.head())
        
        return results_df
        
    else:
        print("No matching genes found between MASH data and significant genes")
        return None


# Example usage:
if __name__ == "__main__":
    # Replace 'your_drug_name' with the actual drug name

    # Process the analysis
    results = process_mash_deg_analysis(drug_name)
    
    # Optional: Additional analysis or visualization can be added here

