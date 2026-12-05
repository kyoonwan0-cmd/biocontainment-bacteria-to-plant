import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapz

# File paths for MRM-LCMS data. Data is provided in "Arabidopsis_MRM_LCMS_Data
# csv_files = [
#     "", # 10uM pC-HSL standards
#     "",
#     "",
#     "", # 5uM pC-HSL standards
#     "",
#     "",
#     "", # 2uM pC-HSL standards
#     "",
#     "",
#     "", # 1uM pC-HSL standards
#     "",
#     "",
#     "", # 250nM pC-HSL standards
#     "",
#     "",
#     "", # 100nM pC-HSL standards
#     "",
#     "",
#     "", # 0nM pC-HSL standards
#     "",
#     "",
#     "", # A. thaliana 10_15_2 tissue samples
#     "",
#     "",
#     "", # A. thaliana WT tissue samples
#     "",
#     ""
# ]

# Define pC-HSL concentration in each standard
standard_conc_uM = [10,10,10,5,5,5,2,2,2,1,1,1,0.25,0.25,0.25,0.1,0.1,0.1,0,0,0]  # uM

# ----- Plot extracted ion chromatograms (EICs) -----
plt.figure(figsize=(9, 5))
for file in csv_files:
    df = pd.read_csv(file, header=1)
    plt.plot(df["X(Seconds)"], df["Y(Counts)"], color='black', linestyle='-')       
plt.title('MRM chromatograms')
plt.xlabel('Retention time (min)') # data in seconds
plt.ylabel('Abundance (count)')
plt.xlim(18, 90) 
plt.xticks(np.arange(18, 96, 6), np.arange(18, 96, 6)/60) # convert seconds to minutes (x-axis)
plt.ylim(0, 9000)
plt.show()
# plt.savefig("figure_name.svg", format="svg") # uncomment to save files

# ----- Calculate pC-HSL concentrations -----
print("----- pC-HSL concentrations in A. thaliana samples -----") # Process each file and display results
start_time = 30 # 0.4 min
end_time = 60 # 1.1 min
retention_time_range = (start_time, end_time)
def calculate_auc(file_path, rt_range):
    df = pd.read_csv(file_path, header=1)
    df = df.rename(columns={'X(Seconds)': 'Retention Time', 'Y(Counts)': 'Abundance'})
    df_filtered = df[(df['Retention Time'] >= rt_range[0]) & (df['Retention Time'] <= rt_range[1])]
    auc = trapz(df_filtered['Abundance'], df_filtered['Retention Time'])
    return auc
AUC_data = [] # prepare empty array for AUC values
for file in csv_files:
    auc_value = calculate_auc(file, retention_time_range)
    AUC_data.append(auc_value)
data_stand = [] # prepare empty array
for i in range(len(standard_conc_uM)): # assign AUC values from pC-HSL standards to their corresponding pC-HSL concentration [uM]
    data_stand.append([AUC_data[i], standard_conc_uM[i]])
data_standards = np.array(data_stand)  # Convert values to np array
X_raw = data_standards[:, 0]  # Extract AUC values (x)
y = data_standards[:, 1]  # Extract concentration (uM) values (y)
X_mean0 = (X_raw[18]+X_raw[19]+X_raw[20])/3 # Calculate the AUC for 0uM pC-HSL standards 
X = X_raw-X_mean0 # Subtract the mean AUC for 0uM pC-HSL standards from each dataset
m = np.sum(X * y) / np.sum(X ** 2) # Linear regression 
b = 0.0 # Have the linear regression pass through the origin (b = 0)
y_pred = m * X # predicted pC-HSL concentration in each sample
ss_residual = np.sum((y - y_pred) ** 2) # Calculate R^2 value for the linear regression
ss_total = np.sum(y ** 2)
r_squared = 1 - (ss_residual / ss_total)
print(f"Linear regression: Concentration(uM)={m:.5f}*AUC (R²={r_squared:.4f})") # Print linear regression equation and R2
# Parameters from sample preparation
sample_mass = 0.15  # Sample mass in grams
extraction_volume = 0.0005  # 500 µL converted to liters
replicates = 3
new_AUC_set1_raw = [] # prepare array with AUC values from 10_15_2 samples
for i in range(replicates):
    j = i+21 # define start for 10_15_2 AUC values (21)
    new_AUC_set1_raw.append(AUC_data[j])
new_AUC_set2_raw = [] # prepare array with AUC values from WT samples
for i in range(replicates):
    j = i+24 # define start for WT AUC values (24)
    new_AUC_set2_raw.append(AUC_data[j])
# Subtract the mean AUC for 0uM pC-HSL standards from each dataset
new_AUC_set1 = new_AUC_set1_raw - X_mean0 # A. thaliana 10_15_2
new_AUC_set2 = new_AUC_set2_raw - X_mean0 # A. thaliana WT
# Convert to numpy arrays
new_AUC_set1 = np.array(new_AUC_set1) # A. thaliana 10_15_2
new_AUC_set2 = np.array(new_AUC_set2) # A. thaliana WT
# Predict the pC-HSL concentrations (uM)
predicted_conc_set1_uM = m * new_AUC_set1 + b # A. thaliana 10_15_2
predicted_conc_set2_uM = m * new_AUC_set2 + b # A. thaliana WT
# Convert concentration to micromoles per gram (umol/g)
predicted_conc_set1_umol = (predicted_conc_set1_uM * extraction_volume) / sample_mass # A. thaliana 10_15_2 (total umol)/(mass of tissue)
predicted_conc_set2_umol = (predicted_conc_set2_uM * extraction_volume) / sample_mass # A. thaliana WT (total umol)/(mass of tissue)
# Convert umol/g to nmol/g
predicted_conc_set1 = predicted_conc_set1_umol * 1000 # A. thaliana 10_15_2
predicted_conc_set2 = predicted_conc_set2_umol * 1000 # A. thaliana WT
# Calculate means (nmol pC-HSL/g)
mean_conc_set1 = np.mean(predicted_conc_set1) # A. thaliana 10_15_2
mean_conc_set2 = np.mean(predicted_conc_set2) # A. thaliana WT
# Calculate means (uM pC-HSL)
mean_conc_set1_uM = np.mean(predicted_conc_set1_uM)
mean_conc_set2_uM = np.mean(predicted_conc_set2_uM)
# Statistical Analysis (uM):
std_wt_uM = np.std(predicted_conc_set2_uM, ddof = 1)
std_sender_uM = np.std(predicted_conc_set1_uM, ddof = 1)
# Statistical Analysis (nmol pC-HSL/g):
std_wt = np.std(predicted_conc_set2, ddof = 1)
std_sender = np.std(predicted_conc_set1, ddof = 1)
# Print predicted pC-HSL concentrations (uM pC-HSL) in A. thaliana 10_15_2 and WT samples and statistics
print(f"WT: {mean_conc_set2_uM:.2f}±{std_wt_uM:.2f} uM pC-HSL/g fresh weight")
print(f"10_15_2: {mean_conc_set1_uM:.2f}±{std_sender_uM:.2f} uM pC-HSL/g fresh weight")
# Print predicted pC-HSL concentrations (nmol pC-HSL/g fresh weight) in A. thaliana 10_15_2 and WT samples and statistics
print(f"WT: {mean_conc_set2:.2f}±{std_wt:.2f} nmol pC-HSL/g fresh weight")
print(f"10_15_2: {mean_conc_set1:.2f}±{std_sender:.2f} nmol pC-HSL/g fresh weight")
# --- Plot datapoints + regression line ---
plt.figure(figsize=(6, 6)) # Format plot
# Configure linear regression to plot
regmax = 80000
x_line = np.linspace(0, regmax, 100)
y_line = m * x_line + b
plt.plot(x_line, y_line, color='black', label="Linear Regression") # Plot linear regression
plt.scatter(X, y, color='grey', label="pC-HSL Standards") # Scatter plot of standards
# Scatter plot values from plant samples
plt.scatter(new_AUC_set1, predicted_conc_set1_uM, color='red', label="10_15_2")
plt.scatter(new_AUC_set2, predicted_conc_set2_uM, color='green', label="WT")
# Format plot
plt.title('Conversion to pC-HSL concentration from MRM chromatograms')
plt.xlabel("Area Under Curve (AU)")
plt.ylabel("pC-HSL Concentration (µM)")
plt.legend()
plt.ylim(0,11)
plt.xlim(0,regmax)
plt.tight_layout()
# Save and show plot
plt.show()
# plt.savefig("figure_name.svg", format="svg") # uncomment to save files
