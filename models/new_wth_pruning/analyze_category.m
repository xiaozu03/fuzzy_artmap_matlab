% --- analyze_categories.m ---
%
% This script loads a trained Fuzzy ARTMAP model and analyzes its
% internal category representations.
%

clear; clc; close all;

% --- 1. Load Model ---
fprintf('Loading model from artmap_results.mat...\n');
try
    load('artmap_results.mat', 'model', 'preproc_stats');
catch
    fprintf('Error: artmap_results.mat not found.\n');
    fprintf('Please run run_artmap_project.m first.\n');
    return;
end

fprintf('Model loaded. Total categories: %d\n\n', model.num_categories);

% --- 2. Analysis 1: Category Distribution per Class ---
% This tells you how the model has allocated its resources.
% Does "Normal" traffic use many categories? Do attacks use few?

fprintf('--- Analysis 1: Category Distribution per Class ---\n');

% Get the predicted label for each category J
% W_ab(J,:) is the one-hot vector, max() finds the index (the label)
[~, category_labels] = max(model.W_ab, [], 2);

% Count how many times each label appears
label_counts = histcounts(category_labels, 0.5:(preproc_stats.num_classes + 0.5));

% Display in a table
class_dist_table = table(preproc_stats.class_labels, label_counts', ...
    'VariableNames', {'Class_Label', 'Category_Count'});
disp(class_dist_table);

fprintf('\nThis table shows the "granularity" of the model.\n');
fprintf('A high count means a class is very diverse (e.g., "Normal" traffic).\n');
fprintf('A low count means a class has a very consistent pattern (e.g., an attack).\n');


% --- 3. Analysis 2: Inspect a Specific Category Prototype ---
% This tells you what a "meaningful" category actually represents.

fprintf('\n--- Analysis 2: Deep Dive into a Category Prototype ---\n');

% --- !!! SET THIS to the category you want to inspect !!! ---
category_to_inspect = 546; 
% -----------------------------------------------------------

if category_to_inspect > model.num_categories
    fprintf('Error: Category %d does not exist. Max is %d.\n', ...
        category_to_inspect, model.num_categories);
    return;
end

% Get the coded prototype from W_a
W_a_J_coded = model.W_a(category_to_inspect, :);
M_a = length(W_a_J_coded);

% Get the label this category maps to
label_num = category_labels(category_to_inspect);

% --- Inverse Transformation ---
% 1. Extract the non-complemented part
W_a_J_scaled = W_a_J_coded(1, 1:(M_a/2));

% 2. Reverse min-max scaling (back to log-scale)
range = preproc_stats.log_max - preproc_stats.log_min;
range(range == 0) = 1; % Handle constant features
W_a_J_log = (W_a_J_scaled .* range) + preproc_stats.log_min;

% 3. Reverse log transform (back to original data scale)
% We must use expm1 (e^x - 1) which is the inverse of log1p (log(x+1))
W_a_J_original = expm1(W_a_J_log);

% --- Display the "Meaning" of the Category ---
fprintf('Inspecting Category %d:\n', category_to_inspect);
fprintf('This category maps to CLASS LABEL: %d\n\n', label_num);
fprintf('This prototype represents a pattern with these (approximate) values:\n');

% Display in a table with feature names
prototype_table = table(preproc_stats.feature_names, W_a_J_original', ...
    'VariableNames', {'Feature', 'Prototype_Value'});
disp(prototype_table);