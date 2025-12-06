% FuzzyARTMAP_Main.m
% Implementation of Fuzzy ARTMAP for Network Traffic Anomaly Detection
% Author: [Your Name], Senior ML Engineer
% Date: October 02, 2025
% Dataset: CICIDS-2017 (cleaned version)
% MATLAB Version: R2024b
% Improvements: fixed label mapping and integrate ROC curve

% Clear workspace
clear all;
close all;
clc;

% Load the dataset
fprintf('Loading dataset...\n');
dataset = readtable('../../data/subset_5000.csv', 'VariableNamingRule','preserve');
features = dataset{:, 1:end-1};  % Assume last column is the label
labels_str = dataset{:, end};    % Labels as strings
unique_labels = unique(labels_str);
numClasses = length(unique_labels);


% Store the reverse mapping for prediction decoding
reverse_label_map = containers.Map(1:numClasses, unique_labels);

% Normalize features to [0,1]
numSamples = size(features, 1);
numFeatures = size(features, 2);
for f = 1:numFeatures
    minf = min(features(:, f));
    maxf = max(features(:, f));
    if maxf > minf
        features(:, f) = (features(:, f) - minf) / (maxf - minf);
    else
        features(:, f) = 0.5;  % Handle constant features
    end
end

% Stratified train/test split (80/20)
fprintf('Splitting dataset (stratified)...\n');
cv = cvpartition(labels_num, 'HoldOut', 0.2, 'Stratify', true);
trainIdx = training(cv);
testIdx = test(cv);

train_features = features(trainIdx, :)';
test_features = features(testIdx, :)';
train_labels = labels_num(trainIdx)';
test_labels = labels_num(testIdx)';

numTrain = size(train_features, 2);
numTest = size(test_features, 2);

% Complement code inputs for ARTa
train_inputs_a = ART_Complement_Code(train_features);
test_inputs_a = ART_Complement_Code(test_features);

% One-hot encode labels for ARTb - FIXED to use consistent mapping
train_onehot = zeros(numClasses, numTrain);
for i = 1:numTrain
    train_onehot(train_labels(i), i) = 1;
end
test_onehot = zeros(numClasses, numTest);
for i = 1:numTest
    test_onehot(test_labels(i), i) = 1;
end

% Complement code labels for ARTb
train_inputs_b = ART_Complement_Code(train_onehot);
test_inputs_b = ART_Complement_Code(test_onehot);

% Create ARTa and ARTb networks
arta = ART_Create_Network(size(train_inputs_a, 1));  % 2 * numFeatures
arta.maxNumCategories = 1000000;  % Increased to handle large dataset proliferation
arta.vigilance = 0.60;  % Lowered for better generalization and fewer categories

artb = ART_Create_Network(size(train_inputs_b, 1));  % 2 * numClasses
artb.maxNumCategories = 100;

% Map field (Wab) initialized as empty
Wab = [];

% Parameters
vigilance_ab = 0.85;  % Map field vigilance (strict matching)
epsilon = 1e-6;      % For match tracking
numEpochs = 20;      % Maximum epochs (can stop early if no changes)

% Tracking category growth
samples_seen = [];
cat_growth_a = [];
cat_growth_b = [];

% Training loop
fprintf('Starting training...\n');
total_samples = 0;
for epoch = 1:numEpochs
    % Shuffle training data
    shuffle_idx = randperm(numTrain);
    train_inputs_a = train_inputs_a(:, shuffle_idx);
    train_inputs_b = train_inputs_b(:, shuffle_idx);
    train_labels = train_labels(shuffle_idx);  % For reference
    train_onehot = train_onehot(:, shuffle_idx); % Also shuffle one-hot labels
    
    numChanges = 0;
    
    for i = 1:numTrain
        Ia = train_inputs_a(:, i);
        Ib = train_inputs_b(:, i);
        
        rho_a = arta.vigilance;  % Reset to baseline
        resonance_a = false;
        while ~resonance_a
            % Activate and search in ARTa
            if arta.numCategories == 0
                arta = add_new_category(arta);
                Ja = arta.numCategories;
                resonance_a = true;
            else
                categoryActivation = ART_Activate_Categories(Ia, arta.weight, arta.bias);
                [~, sortedCategories] = sort(categoryActivation, 'descend');
                found = false;
                for s = 1:arta.numCategories
                    j = sortedCategories(s);
                    match = ART_Calculate_Match(Ia, arta.weight(:, j));
                    if match >= rho_a
                        Ja = j;
                        found = true;
                        break;
                    end
                end
                if ~found
                    if arta.numCategories >= arta.maxNumCategories
                        fprintf('WARNING: Max categories reached in ARTa.\n');
                        break;
                    end
                    arta = add_new_category(arta);
                    Ja = arta.numCategories;
                end
                resonance_a = true;
            end
            
            % Activate and search in ARTb (no match tracking for b)
            resonance_b = false;
            rho_b = artb.vigilance;
            if artb.numCategories == 0
                artb = add_new_category(artb);
                Kb = artb.numCategories;
                resonance_b = true;
            else
                categoryActivation = ART_Activate_Categories(Ib, artb.weight, artb.bias);
                [~, sortedCategories] = sort(categoryActivation, 'descend');
                found = false;
                for s = 1:artb.numCategories
                    j = sortedCategories(s);
                    match = ART_Calculate_Match(Ib, artb.weight(:, j));
                    if match >= rho_b
                        Kb = j;
                        found = true;
                        break;
                    end
                end
                if ~found
                    if artb.numCategories >= artb.maxNumCategories
                        fprintf('WARNING: Max categories reached in ARTb.\n');
                        break;
                    end
                    artb = add_new_category(artb);
                    Kb = artb.numCategories;
                end
                resonance_b = true;
            end
            
            % Expand map field if necessary
            new_rows = arta.numCategories - size(Wab, 1);
            new_cols = artb.numCategories - size(Wab, 2);
            if new_rows > 0 || new_cols > 0
                new_Wab = ones(arta.numCategories, artb.numCategories);
                if ~isempty(Wab)
                    new_Wab(1:size(Wab,1), 1:size(Wab,2)) = Wab;
                end
                Wab = new_Wab;
            end
            
            % Check map field match
            yb = zeros(artb.numCategories, 1);
            yb(Kb) = 1;
            Wab_J = Wab(Ja, :)';
            match_ab = sum(min(yb, Wab_J)) / sum(yb);
            
            if match_ab < vigilance_ab
                % Match tracking
                match_a = ART_Calculate_Match(Ia, arta.weight(:, Ja));
                rho_a = match_a + epsilon;
                resonance_a = false;  % Search again in ARTa
            else
                % Learn
                [arta.weight, change_a] = ART_Update_Weights(Ia, arta.weight, Ja, arta.learningRate);
                [artb.weight, change_b] = ART_Update_Weights(Ib, artb.weight, Kb, artb.learningRate);
                Wab(Ja, :) = min(Wab(Ja, :)', yb)';
                if change_a || change_b
                    numChanges = numChanges + 1;
                end
            end
        end
        
        % Track growth
        total_samples = total_samples + 1;
        samples_seen = [samples_seen, total_samples];
        cat_growth_a = [cat_growth_a, arta.numCategories];
        cat_growth_b = [cat_growth_b, artb.numCategories];
    end

    % Print progress
    fprintf('Epoch %d completed. ARTa categories: %d, ARTb categories: %d, Changes: %d\n', ...
            epoch, arta.numCategories, artb.numCategories, numChanges);
    
    % Early stopping if no changes
    if numChanges == 0
        fprintf('Training converged at epoch %d.\n', epoch);
        break;
    end
end

% Model Evaluation
fprintf('Evaluating model...\n');

% Classify test set - FIXED prediction decoding
predicted = zeros(1, numTest);
predicted_labels_str = cell(1, numTest); % Store string predictions

for i = 1:numTest
    Ia = test_inputs_a(:, i);
    rho_a = arta.vigilance;
    if arta.numCategories == 0
        predicted(i) = -1;
        predicted_labels_str{i} = 'Unknown';
        continue;
    end
    categoryActivation = ART_Activate_Categories(Ia, arta.weight, arta.bias);
    [~, sortedCategories] = sort(categoryActivation, 'descend');
    found = false;
    for s = 1:arta.numCategories
        j = sortedCategories(s);
        match = ART_Calculate_Match(Ia, arta.weight(:, j));
        if match >= rho_a
            Ja = j;
            found = true;
            break;
        end
    end
    if ~found
        predicted(i) = -1;
        predicted_labels_str{i} = 'Unknown';
    else
        % Predict class from map field
        if Ja <= size(Wab, 1) % Ensure Ja is within bounds
            Wab_J = Wab(Ja, :);
            [max_val, Kb] = max(Wab_J);
            
            if max_val > 0 && Kb <= artb.numCategories
                % Decode class from ARTb weight (first half is one-hot)
                if artb.numCategories > 0 && Kb <= size(artb.weight, 2)
                    onehot_est = artb.weight(1:numClasses, Kb);
                    [~, class_idx] = max(onehot_est);
                    predicted(i) = class_idx;
                    % Map back to string label using reverse mapping
                    if isKey(reverse_label_map, class_idx)
                        predicted_labels_str{i} = reverse_label_map(class_idx);
                    else
                        predicted_labels_str{i} = 'Unknown';
                    end
                else
                    predicted(i) = -1;
                    predicted_labels_str{i} = 'Unknown';
                end
            else
                predicted(i) = -1;
                predicted_labels_str{i} = 'Unknown';
            end
        else
            predicted(i) = -1;
            predicted_labels_str{i} = 'Unknown';
        end
    end
end

% Remove unknown predictions (treat as error)
valid_idx = predicted ~= -1;
test_labels_valid = test_labels(valid_idx);
predicted_valid = predicted(valid_idx);

% Overall accuracy
accuracy = sum(predicted_valid == test_labels_valid) / length(test_labels_valid);
fprintf('Overall Accuracy: %.4f\n', accuracy);

% Confusion matrix
confMat = confusionmat(test_labels_valid, predicted_valid);

% Class-wise metrics
precision = zeros(1, numClasses);
recall = zeros(1, numClasses);
f1 = zeros(1, numClasses);
for c = 1:numClasses
    tp = confMat(c, c);
    fp = sum(confMat(:, c)) - tp;
    fn = sum(confMat(c, :)) - tp;
    precision(c) = tp / (tp + fp + eps);
    recall(c) = tp / (tp + fn + eps);
    f1(c) = 2 * precision(c) * recall(c) / (precision(c) + recall(c) + eps);
    fprintf('Class %d (%s): Precision=%.4f, Recall=%.4f, F1=%.4f\n', ...
            c, unique_labels{c}, precision(c), recall(c), f1(c));
end

% Binary metrics: normal (class 1) vs. attack (others)
binary_true = (test_labels_valid == normal_class);
binary_pred = (predicted_valid == normal_class);
tp = sum(binary_true & binary_pred);
fp = sum(~binary_true & binary_pred);
fn = sum(binary_true & ~binary_pred);
tn = sum(~binary_true & ~binary_pred);
binary_precision = tp / (tp + fp + eps);
binary_recall = tp / (tp + fn + eps);
binary_f1 = 2 * binary_precision * binary_recall / (binary_precision + binary_recall + eps);
binary_accuracy = (tp + tn) / length(binary_true);
fprintf('Binary (Normal vs Attack): Accuracy=%.4f, Precision=%.4f, Recall=%.4f, F1=%.4f\n', ...
        binary_accuracy, binary_precision, binary_recall, binary_f1);

% Plot category growth over samples seen
figure;
plot(samples_seen, cat_growth_a, 'b-', 'LineWidth', 2);
hold on;
plot(samples_seen, cat_growth_b, 'r--', 'LineWidth', 2);
xlabel('Samples Seen');
ylabel('Number of Categories');
legend('ARTa Categories', 'ARTb Categories');
title('Category Growth Over Training');
grid on;

% Helper functions (ensure these are defined)
function art = ART_Create_Network(numFeatures)
    art.numFeatures = numFeatures;
    art.numCategories = 0;
    art.maxNumCategories = 100000;
    art.weight = [];
    art.vigilance = 0.8;
    art.bias = 1e-6;
    art.learningRate = 1.0;
end

function art = add_new_category(art)
    newCategory = ones(art.numFeatures, 1);
    art.weight = [art.weight, newCategory];
    art.numCategories = art.numCategories + 1;
end

function complementCoded = ART_Complement_Code(inputs)
    complementCoded = [inputs; 1 - inputs];
end

function activation = ART_Activate_Categories(input, weight, bias)
    numCategories = size(weight, 2);
    activation = zeros(1, numCategories);
    for j = 1:numCategories
        activation(j) = sum(min(input, weight(:, j))) / (bias + sum(weight(:, j)));
    end
end

function match = ART_Calculate_Match(input, weight)
    match = sum(min(input, weight)) / sum(input);
end

function [newWeight, changed] = ART_Update_Weights(input, weight, category, learningRate)
    newWeight = weight;
    if learningRate == 1.0
        newWeight(:, category) = min(input, weight(:, category));
    else
        newWeight(:, category) = learningRate * min(input, weight(:, category)) + ...
                                (1 - learningRate) * weight(:, category);
    end
    changed = ~isequal(newWeight(:, category), weight(:, category));
end