% --- run_artmap_project.m ---
%
% Main script to run the Fuzzy ARTMAP Network Traffic Anomaly Detection project.
%

clear; clc; close all;
rng(1);

%% 1. Parameters
% Data parameters
data_file = '../../data/subset_40000.csv';
test_split_ratio = 0.2; % 30% for testing, 70% for training

% ARTMAP Parameters
rho_a_baseline = 0.85; 

% Choice parameter (alpha > 0). Small value is typical.
choice_alpha = 0.001; 

% Learning rate (beta, 0 to 1). 1.0 = fast learning.
learning_beta = 1.0;

% Pruning threshold. 
% 0 = no pruning. 
% 500 = prune any category not used for 500 samples.
pruning_threshold = 0;

%% 2. Load and Preprocess Data
fprintf('Loading and preprocessing data...\n');
% Load the raw data using readtable to get headers
T = readtable(data_file, 'VariableNamingRule','preserve');
raw_data = table2array(T);

% Store feature names
preproc_stats.feature_names = T.Properties.VariableNames(1:end-1)';

% Separate features (X) and labels (Y)
X_raw = raw_data(:, 1:end-1);
Y_raw = raw_data(:, end);

% --- Preprocessing Pipeline ---

% 1. Handle Negative Values (shift so min is 0)
min_vals = min(X_raw, [], 1);
preproc_stats.min_vals_raw = min_vals;
for i = 1:size(X_raw, 2)
    if min_vals(i) < 0
        X_raw(:, i) = X_raw(:, i) - min_vals(i);
    end
end

% 2. Logarithmic Transform (log1p)
X_log = log(X_raw + 1);

% 3. Min-Max Scaling (to [0, 1])
% We do this manually to save the min/max for later analysis
preproc_stats.log_min = min(X_log, [], 1);
preproc_stats.log_max = max(X_log, [], 1);

% Calculate range, handle constant features (where range=0)
range = preproc_stats.log_max - preproc_stats.log_min;
range(range == 0) = 1; % Avoid divide-by-zero

X_scaled = (X_log - preproc_stats.log_min) ./ range;

% This scales data to [0, 1]
X_scaled_temp = (X_log - preproc_stats.log_min) ./ range;

% Add small bias to avoid exact 0s and 1s ---
% Squash the [0, 1] range to [bias, 1-bias]
bias = 1e-6; % A small positive value
X_scaled = (X_scaled_temp * (1 - 2*bias)) + bias;

% 4. Complement Coding (Essential for Fuzzy ART)
X_processed = [X_scaled, 1 - X_scaled];
fprintf('Data processed. New feature dimension (with complement coding): %d\n', size(X_processed, 2));

% 5. Preprocess Labels (One-Hot Encoding for ARTb)
num_classes = length(unique(Y_raw));
preproc_stats.num_classes = num_classes;
preproc_stats.class_labels = unique(Y_raw);

Y_processed = dummyvar(Y_raw);

%% 3. Split Data (Train/Test)
fprintf('Splitting data into training and testing sets...\n');
% Create a cross-validation partition
cv = cvpartition(Y_raw, 'HoldOut', test_split_ratio);
idx_train = training(cv);
idx_test = test(cv);

% Training set
X_train = X_processed(idx_train, :);
Y_train_vec = Y_processed(idx_train, :); % One-hot vectors
Y_train_labels = Y_raw(idx_train);      % Original labels [1, 2...]

% Testing set
X_test = X_processed(idx_test, :);
Y_test_vec = Y_processed(idx_test, :); % One-hot vectors
Y_test_labels = Y_raw(idx_test);      % Original labels [1, 2...]

fprintf('Training samples: %d\n', size(X_train, 1));
fprintf('Testing samples: %d\n', size(X_test, 1));

%% 4. Train the Fuzzy ARTMAP Model
fprintf('Training Fuzzy ARTMAP...\n');
[model, category_growth] = FuzzyARTMAP_Train(X_train, Y_train_vec, ...
                                    rho_a_baseline, choice_alpha, learning_beta, pruning_threshold);
fprintf('Training complete. Total ARTa categories created: %d\n', model.num_categories);

%% 5. Test the Model
fprintf('Testing model performance...\n');
Y_pred_labels = FuzzyARTMAP_Test(X_test, model);

%% 6. Evaluation Level 1: Classification Performance
fprintf('--- Evaluation: Classification Performance ---\n');

% Get the complete list of all classes from the original dataset
all_classes = unique(Y_raw);
class_names = cellstr(num2str(all_classes));

% Create Confusion Matrix
figure;
cm = confusionchart(Y_test_labels, Y_pred_labels);
cm.Title = 'Fuzzy ARTMAP Classification Performance';
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';

% Calculate Precision, Recall, F1-Score per class
stats = confusionmatStats(Y_test_labels, Y_pred_labels, all_classes);

fprintf('Metrics per Class:\n');
% Display results in a table
% This line will now work, as all_classes and stats.precision will both have 5 rows
metrics_table = table(class_names, stats.precision, stats.recall, stats.F1score, ...
    'VariableNames', {'Class', 'Precision', 'Recall', 'F1_Score'});
disp(metrics_table);

fprintf('\nOverall Accuracy: %.2f%%\n', stats.accuracy * 100);
total_samples_seen = size(X_train, 1);
save('artmap_results.mat');

%% 7. Evaluation Level 2: Internal Representation
fprintf('--- Evaluation: Internal Representation ---\n');

figure;
plot(1:length(category_growth), category_growth, 'LineWidth', 2);
title('Internal Category Growth');
xlabel('Training Samples Seen');
ylabel('Number of ARTa Categories');
grid on;
fprintf('Category growth plot has been generated.\n');
fprintf('Analysis complete.\n');
fprintf('Progressed Done and Saved.\n');