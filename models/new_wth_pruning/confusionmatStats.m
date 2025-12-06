% --- confusionmatStats.m (Updated) ---
%
% Calculates precision, recall, F1, and accuracy from confusion matrix.
%
% Inputs:
%   group: True labels
%   grouphat: Predicted labels
%   all_classes: A vector of all possible class labels (e.g., [1; 2; 3; 4; 5])
%
% Outputs:
%   stats: A struct with .precision, .recall, .F1score, .accuracy
%

function stats = confusionmatStats(group, grouphat, all_classes)
    % Compute confusion matrix, forcing it to use all_classes
    % This ensures the matrix is always N-by-N (e.g., 5x5)
    C = confusionmat(group, grouphat, 'Order', all_classes);
    
    % Calculate metrics
    diag_C = diag(C);
    sum_rows = sum(C, 2);
    sum_cols = sum(C, 1)';
    
    % Precision (Positive Predictive Value)
    precision = diag_C ./ sum_cols;
    % Recall (True Positive Rate)
    recall = diag_C ./ sum_rows;
    % F1 Score
    F1score = 2 * (precision .* recall) ./ (precision + recall);
    
    % Handle NaNs that result from 0/0 divisions (e.g., a class was
    % never predicted, resulting in sum_cols = 0)
    precision(isnan(precision)) = 0;
    recall(isnan(recall)) = 0;
    F1score(isnan(F1score)) = 0;
    
    % Overall Accuracy
    accuracy = sum(diag_C) / sum(C, 'all');
    
    % Package stats
    stats.precision = precision;
    stats.recall = recall;
    stats.F1score = F1score;
    stats.accuracy = accuracy;
    stats.confusionMat = C;
end