%  Main Experiment: Fuzzy ARTMAP for Network Anomaly Detection
%
%  This script performs the full process:
%  1. Load data
%  2. Preprocess data (Log Transform + MinMax Scaling)
%  3. Format data (Transpose + Complement Coding)
%  4. Create and Train the ARTMAP network
%  5. Test the network and Evaluate performance

%% 0. Setup Environment
clear;         % Clear all variables
clc;           % Clear the command window
close all;     % Close all figures
fprintf('Setting up environment...\n');


%% 1. Load Data
fprintf('Loading dataset: subset_10000.csv...\n');
dataTable = readtable('../../data/subset_10000.csv', 'VariableNamingRule','preserve');

% Separate features (X) and labels (Y)
inputFeatures = dataTable(:, 1:19); % All feature columns
labels = dataTable.Label;           % The 'Label' column

% Get key parameters
numSamples = size(inputFeatures, 1);
numFeatures_raw = size(inputFeatures, 2);
uniqueClasses = unique(labels);
numClasses = length(uniqueClasses);

fprintf('Data loaded: %d samples, %d features.\n', numSamples, numFeatures_raw);
fprintf('Found %d unique classes.\n\n', numClasses);


%% 2. Create Training and Test Sets
fprintf('Splitting data into 80%% train / 20%% test...\n');
% Create a cross-validation partition
cv = cvpartition(numSamples, 'HoldOut', 0.2);
idxTest = cv.test; % 1s for test data, 0s for training data

% Training Set (80%)
X_train_table = inputFeatures(~idxTest, :);
Y_train = labels(~idxTest, :);

% Test Set (20%)
X_test_table = inputFeatures(idxTest, :);
Y_test = labels(idxTest, :);

fprintf('Training samples: %d\n', size(X_train_table, 1));
fprintf('Test samples: %d\n\n', size(X_test_table, 1));


%% 3. Preprocessing (Log Transform + MinMax Scaling)
fprintf('Preprocessing data (Log + MinMax)...\n');

% Convert tables to arrays for math operations
X_train_mat = table2array(X_train_table);
X_test_mat = table2array(X_test_table);

% As discussed, identify highly skewed features for Log Transform.
% These are typically durations, byte/packet counts, and IATs.
% Based on the CSV, likely columns are: 2, 3, 4, 5, 6, 7, 8, 9, 10, 16
skewed_cols = [2, 3, 4, 5, 6, 7, 8, 9, 10, 16]; 
fprintf('Applying log(x+1) transform to %d skewed columns...\n', length(skewed_cols));

for k = 1:length(skewed_cols)
    col_idx = skewed_cols(k);
    % Apply log1p (which is log(x+1)) to handle zeros
    X_train_mat(:, col_idx) = log1p(X_train_mat(:, col_idx));
    X_test_mat(:, col_idx) = log1p(X_test_mat(:, col_idx));
end

% Now, apply MinMax Scaling
% 3a. Calculate Min/Max parameters *from training data ONLY*
[X_min, X_max] = bounds(X_train_mat, 1); % Get min/max for each column
range = X_max - X_min;
range(range == 0) = 1; % Avoid division by zero if a column is constant

% 3b. Scale Training Data to [0, 1]
X_train_scaled = (X_train_mat - X_min) ./ range;

% 3c. Scale Test Data *using training parameters*
X_test_scaled = (X_test_mat - X_min) ./ range;

% Clamp test data to [0, 1] in case of out-of-bounds values
X_test_scaled(X_test_scaled > 1) = 1;
X_test_scaled(X_test_scaled < 0) = 0;

fprintf('Preprocessing complete.\n\n');


%% 4. Format Data for ARTMAP
fprintf('Formatting data for ARTMAP functions...\n');

% 4a. Transpose data to the required [Features x Samples] format
X_train_T = X_train_scaled';
Y_train_T = Y_train'; % Becomes a 1 x N row vector

X_test_T = X_test_scaled';
Y_test_T = Y_test'; % Becomes a 1 x N row vector

% 4b. Apply Complement Coding
fprintf('Applying complement coding...\n');
ccInput_train = ART_Complement_Code(X_train_T);
ccInput_test = ART_Complement_Code(X_test_T);

[numFeatures_cc, ~] = size(ccInput_train);
fprintf('Data complement coded. New feature count: %d.\n\n', numFeatures_cc);


%% 5. Create and Train the ARTMAP Network
fprintf('Creating ARTMAP network...\n');
net = ARTMAP_Create_Network(numFeatures_cc, numClasses);

% --- OPTIONAL: TUNE PARAMETERS ---
net.vigilance = 0.8;  % Stricter (0 to 1). Higher = more categories.
net.numEpochs = 20;   % Max training cycles
net.learningRate = 1.0; % 1.0 = fast learning
% ---------------------------------

fprintf('Training network... This may take a moment.\n');
% Pass the untrained 'net', training data, and training labels
trainedNet = ARTMAP_Learn(net, ccInput_train, Y_train_T);

fprintf('Training complete!\n');
fprintf('Total categories created: %d\n\n', trainedNet.numCategories);

% trainedNet is the final output from ARTMAP_Learn
fprintf('Saving trained model and scaling parameters...\n');
save('model.mat', 'trainedNet', 'X_min', 'range', 'skewed_cols');

%% 6. Test and Evaluate the Network
fprintf('Classifying test data...\n');
% Classify the test data using the fully trained network
predictions = ARTMAP_Classify(trainedNet, ccInput_test);

% Handle -1 (unclassified) samples. We'll map them to class 0.
predictions(predictions == -1) = 0; 
fprintf('Classification complete.\n\n');

% --- Evaluation 1: Category Growth ---
fprintf('Plotting category growth...\n');
figure;
plot(trainedNet.categoryGrowth);
title('ARTMAP Category Growth During Training');
xlabel('Training Sample Number');
ylabel('Total Categories');
grid on;

% --- Evaluation 2: Confusion Matrix ---
fprintf('Plotting confusion matrix...\n');
figure;
% confusionchart is the best tool for this
cm = confusionchart(Y_test_T, predictions);
cm.Title = 'ARTMAP Network Traffic Classification';
cm.RowSummary = 'row-normalized'; % Shows Recall
cm.ColumnSummary = 'column-normalized'; % Shows Precision

% --- Evaluation 3: Detailed Metrics (Precision, Recall, F1) ---
fprintf('Calculating detailed metrics...\n');

% Let's analyze the classified vs. unclassified samples
numUnclassified = sum(predictions == 0);
totalTest = length(predictions);
fprintf('Total unclassified samples: %d (%.2f%% of test set)\n', ...
        numUnclassified, 100 * numUnclassified / totalTest);

% For metrics, let's only use samples the network *did* classify
classified_idx = predictions ~= 0;
Y_test_classified = Y_test_T(classified_idx);
predictions_classified = predictions(classified_idx);

% Get the raw confusion matrix for calculations
C = confusionmat(Y_test_classified, predictions_classified);

% Get metrics per class
diagC = diag(C);
sum_rows = sum(C, 2); % Ground truth (for Recall)
sum_cols = sum(C, 1)'; % Predictions (for Precision)

% Avoid division by zero
sum_rows(sum_rows == 0) = 1e-9;
sum_cols(sum_cols == 0) = 1e-9;

precision = diagC ./ sum_cols;
recall = diagC ./ sum_rows;
f1 = 2 * (precision .* recall) ./ (precision + recall);
f1(isnan(f1)) = 0; % Handle 0/0 cases

% Display in a table
classNames = string(unique(Y_test));
T_metrics = table(classNames, precision, recall, f1);

fprintf('\nClassification Metrics (for classified samples only):\n');
disp(T_metrics);

fprintf('\n--- Experiment Finished ---\n');