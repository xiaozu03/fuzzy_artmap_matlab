clear; clc;

%% 1. Parameters
new_data_file = '../../data/testing_subset/subset_10000_testing.csv'; % Your new 19-column CSV file
output_file = 'predictions_result.csv'; % File to save the results
num_features = 19; % Expected number of features

%% 2. Load Model and Preprocessing Statistics
fprintf('Loading model and preprocessing stats...\n');
try
    load('artmap_results.mat', 'model', 'preproc_stats');
catch
    fprintf('Error: artmap_results.mat not found.\n');
    fprintf('Please run run_artmap_project.m first to create this file.\n');
    return;
end

%% 3. Load New Data
fprintf('Loading new data from %s...\n', new_data_file);
try
    % Use readtable to handle potential headers
    T_new = readtable(new_data_file, 'VariableNamingRule','preserve');
    X_new_raw = table2array(T_new);
catch
    fprintf('Error loading data. Trying readmatrix...\n');
    try
        X_new_raw = readmatrix(new_data_file);
    catch e
        fprintf('Error: Could not load %s.\n', new_data_file);
        rethrow(e);
    end
end

% Validation
if size(X_new_raw, 2) == (num_features + 1)
    fprintf('Warning: Data has %d columns, but expected %d. Using first %d columns.\n', size(X_new_raw, 2), num_features, num_features);
    X_new_raw = X_new_raw(:, 1:num_features);
elseif size(X_new_raw, 2) ~= num_features
    fprintf('Error: New data has %d columns. Model was trained on %d features.\n', size(X_new_raw, 2), num_features);
    return;
end

%% 4. Apply EXACT Preprocessing Pipeline
fprintf('Applying preprocessing pipeline...\n');

% 1. Handle Negative Values (using SAVED min_vals_raw)
min_vals = preproc_stats.min_vals_raw;
for i = 1:size(X_new_raw, 2)
    if min_vals(i) < 0
        X_new_raw(:, i) = X_new_raw(:, i) - min_vals(i);
    end
end

% 2. Logarithmic Transform (log1p)
X_new_log = log(X_new_raw + 1);

% 3. Min-Max Scaling (using SAVED log_min and log_max)

% --- CRITICAL: Clip data to the training range ---
% Any new data outside the original [min, max] range must be
% "clipped" to that range to avoid values < 0 or > 1 after scaling.
X_new_log = max(X_new_log, preproc_stats.log_min);
X_new_log = min(X_new_log, preproc_stats.log_max);

% Apply scaling
range = preproc_stats.log_max - preproc_stats.log_min;
range(range == 0) = 1; % Avoid divide-by-zero
X_new_scaled_temp = (X_new_log - preproc_stats.log_min) ./ range;

% 4. Add small bias (using same bias value)
bias = 1e-6; 
X_new_scaled = (X_new_scaled_temp * (1 - 2*bias)) + bias;

% 5. Complement Coding
X_new_processed = [X_new_scaled, 1 - X_new_scaled];
fprintf('Preprocessing complete.\n');

%% 5. Make Predictions
fprintf('Running predictions...\n');
Y_pred_labels = FuzzyARTMAP_Test(X_new_processed, model);

%% 6. Save and Display Results
fprintf('Predictions complete.\n');
fprintf('Saving %d predictions to %s...\n', length(Y_pred_labels), output_file);

% Save to CSV
writematrix(Y_pred_labels, output_file);

% Display a summary
figure;
histogram(Y_pred_labels, 'BinMethod', 'integer');
title('Distribution of Predicted Labels');
xlabel('Predicted Label');
ylabel('Count');
grid on;

fprintf('Done.\n');

fprintf('--- Prediction Summary ---\n');

% Get all possible class labels from the saved stats
all_classes = preproc_stats.class_labels;
total_samples = length(Y_pred_labels);

% Use histcounts to count predictions for each class
% We define the bins to be [0.5, 1.5, 2.5, ..., N+0.5]
bin_edges = [all_classes - 0.5; all_classes(end) + 0.5];
counts = histcounts(Y_pred_labels, bin_edges);

% Display the counts
for i = 1:length(all_classes)
    class_label = all_classes(i);
    class_count = counts(i);
    percentage = (class_count / total_samples) * 100;
    fprintf('Class %d: \t%d samples \t(%.2f%%)\n', class_label, class_count, percentage);
end
fprintf('---------------------------\n');
fprintf('Total: \t%d samples\n', total_samples);