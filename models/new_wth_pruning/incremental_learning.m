% --- incremental_learning.m (Updated with Full Evaluation) ---
%
% This script implements online (continuous) learning.
% 1. Loads a previously trained model.
% 2. Loads a NEW batch of data WITH LABELS.
% 3. Preprocesses the new data.
% 4. TESTS the model on the new data (generates confusion matrix).
% 5. TRAINS the model on the new data (incremental learning).
% 6. PLOTS the continuous category growth.
% 7. Saves the updated model.
%
clear; clc; close all;

%% 1. Parameters
new_data_file = '../../data/subset_10000.csv'; 
rho_a_baseline = 0.85;
choice_alpha = 0.001;
learning_beta = 1.0;
pruning_threshold = 0;
num_features = 19;

%% 2. Load Existing Model and Preprocessing Statistics
fprintf('Loading existing model from artmap_results.mat...\n');
try
    % --- UPDATED ---
    load('artmap_results.mat', 'model', 'preproc_stats', 'total_samples_seen');
catch
    fprintf('Error: artmap_results.mat not found or is missing variables.\n');
    fprintf('Please re-run run_artmap_project.m first to create this file.\n');
    return;
end
fprintf('Model loaded. Starting with %d categories.\n', model.num_categories);
fprintf('Model has already seen %d training samples.\n', total_samples_seen);

%% 3. Load New LABELED Data
fprintf('Loading new labeled data from %s...\n', new_data_file);
try
    new_data = readmatrix(new_data_file);
catch e
    fprintf('Error: Could not load %s.\n', new_data_file);
    rethrow(e);
end

% Separate features and labels
if size(new_data, 2) ~= (num_features + 1)
    fprintf('Error: New data has %d columns. Expected %d features + 1 label column.\n', ...
        size(new_data, 2), num_features);
    return;
end
X_new_raw = new_data(:, 1:num_features);
Y_new_raw = new_data(:, end);

%% 4. Apply EXACT Preprocessing Pipeline (to Features)
fprintf('Applying preprocessing pipeline to new features...\n');
min_vals = preproc_stats.min_vals_raw;
for i = 1:size(X_new_raw, 2)
    if min_vals(i) < 0
        X_new_raw(:, i) = X_new_raw(:, i) - min_vals(i);
    end
end
X_new_log = log(X_new_raw + 1);
X_new_log = max(X_new_log, preproc_stats.log_min);
X_new_log = min(X_new_log, preproc_stats.log_max);
range = preproc_stats.log_max - preproc_stats.log_min;
range(range == 0) = 1; 
X_new_scaled_temp = (X_new_log - preproc_stats.log_min) ./ range;
bias = 1e-6; 
X_new_scaled = (X_new_scaled_temp * (1 - 2*bias)) + bias;
X_a = [X_new_scaled, 1 - X_new_scaled];

%% 5. Preprocess New Labels
fprintf('Preprocessing new labels...\n');
Y_b = dummyvar(Y_new_raw);
% Pad the label vectors if new batch doesn't contain all classes
if size(Y_b, 2) < preproc_stats.num_classes
    Y_b = [Y_b, zeros(size(Y_b,1), preproc_stats.num_classes - size(Y_b, 2))];
end
% (Note: This script doesn't support adding *brand new* classes, 
% e.g., Label 6, but handles all other cases)

%% 6. --- NEW: Test Model (Pre-Learning) ---
% Test the model's performance on the new data *before* learning from it.
fprintf('--- Evaluation (Pre-Learning) ---\n');
fprintf('Testing model performance on new data...\n');
Y_pred_labels = FuzzyARTMAP_Test(X_a, model);

% Get the complete list of all classes
all_classes = preproc_stats.class_labels;
class_names = cellstr(num2str(all_classes));

% Create Confusion Matrix
figure;
cm = confusionchart(Y_new_raw, Y_pred_labels, 'Title', 'Performance *Before* Incremental Learning');
cm.RowSummary = 'row-normalized';

% Calculate Precision, Recall, F1-Score per class
stats = confusionmatStats(Y_new_raw, Y_pred_labels, all_classes);
fprintf('Metrics per Class (Before Learning):\n');
metrics_table = table(class_names, stats.precision, stats.recall, stats.F1score, ...
    'VariableNames', {'Class', 'Precision', 'Recall', 'F1_Score'});
disp(metrics_table);
fprintf('\nOverall Accuracy (Before Learning): %.2f%%\n', stats.accuracy * 100);

%% 7. Run Incremental Learning
fprintf('Starting incremental learning with %d new samples...\n', size(X_a, 1));
[model_updated, growth_during_update] = FuzzyARTMAP_Train(X_a, Y_b, ...
    rho_a_baseline, choice_alpha, learning_beta, pruning_threshold, model);
fprintf('Incremental learning complete.\n');
fprintf('Model now has %d categories.\n', model_updated.num_categories);

%% 8. --- NEW: Plot Continuous Category Growth ---
fprintf('Plotting continuous category growth...\n');

% Create an x-axis that *continues* from the previous training
x_axis = (total_samples_seen + 1) : (total_samples_seen + length(growth_during_update));

figure;
plot(x_axis, growth_during_update, 'LineWidth', 2);
title('Continuous Category Growth');
xlabel('Total Training Samples Seen');
ylabel('Total Number of ARTa Categories');
grid on;
drawnow; % Ensure plot updates

%% 9. Save Updated Model
fprintf('Saving updated model back to artmap_results.mat...\n');

% Update the total samples seen
total_samples_seen = total_samples_seen + size(X_a, 1);
% Overwrite the 'model' variable and save
model = model_updated; 

save('artmap_results.mat', 'model', 'preproc_stats', 'total_samples_seen');
fprintf('Done. Model has now seen a total of %d samples.\n', total_samples_seen);