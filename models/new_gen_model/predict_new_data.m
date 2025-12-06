%  ARTMAP Prediction Script
%
%  This script loads a pre-trained ARTMAP model and its
%  preprocessing parameters to classify new, unlabeled data.
%

%% 0. Setup
clear;
clc;
close all;

%% 1. Load Model and New Data
fprintf('Loading pre-trained model and scaling parameters...\n');
load('model.mat'); % Loads trainedNet, X_min, range, skewed_cols

fprintf('Loading new test data: subset_10000_testing.csv...\n');
% readtable assumes first row is headers, which is fine
testTable = readtable('../../data/testing_subset/subset_10000_testing.csv');

% Convert to a matrix (it has 19 columns)
X_test_mat = table2array(testTable);

if size(X_test_mat, 2) ~= 19
    error('Test data does not have 19 feature columns. Please check file.');
end

fprintf('Data loaded. Found %d new samples to predict.\n\n', size(X_test_mat, 1));


%% 2. Apply Preprocessing Pipeline (Using *Training* Parameters)
fprintf('Applying preprocessing pipeline...\n');

% 2a. Apply Log Transform
fprintf('Applying log(x+1) transform...\n');
for k = 1:length(skewed_cols)
    col_idx = skewed_cols(k);
    % Apply log1p (which is log(x+1)) to handle zeros
    X_test_mat(:, col_idx) = log1p(X_test_mat(:, col_idx));
end

% 2b. Apply MinMax Scaling (using saved 'X_min' and 'range')
fprintf('Applying MinMax scaling (using training parameters)...\n');
X_test_scaled = (X_test_mat - X_min) ./ range;

% 2c. Clamp data to [0, 1]
% New data might have values outside the original training range.
X_test_scaled(X_test_scaled > 1) = 1;
X_test_scaled(X_test_scaled < 0) = 0;

fprintf('Preprocessing complete.\n\n');


%% 3. Format Data for ARTMAP
fprintf('Formatting data for ARTMAP functions...\n');

% 3a. Transpose data to the required [Features x Samples] format
X_test_T = X_test_scaled';

% 3b. Apply Complement Coding
ccInput_test = ART_Complement_Code(X_test_T);

fprintf('Data complement coded. Feature count: %d.\n\n', size(ccInput_test, 1));


%% 4. Run Classification
fprintf('Running classification...\n');
% Use the trainedNet to classify the new, processed data
predictions_vector = ARTMAP_Classify(trainedNet, ccInput_test);

% Handle any -1 (unclassified) samples. Let's map them to 0.
predictions_vector(predictions_vector == -1) = 0; % 0 = 'Unclassified'

fprintf('Classification complete.\n\n');


%% 5. Save Results
fprintf('Saving predictions to predictions_output.csv...\n');

% Transpose the vector to be a single column
Predictions = predictions_vector';

% Create a table and write it to a CSV file
T_predictions = table(Predictions);
writetable(T_predictions, 'predictions_output.csv');

fprintf('All done. Predictions are saved in predictions_output.csv\n');