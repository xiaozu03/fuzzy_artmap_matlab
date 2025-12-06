% --- FuzzyARTMAP_Test.m ---
%
% Uses a trained Fuzzy ARTMAP model to make predictions.
%
% Inputs:
%   X_a_test: Test data (complement-coded, scaled)
%   model: The trained model struct from FuzzyARTMAP_Train
%
% Outputs:
%   Y_pred_labels: The predicted class labels (e.g., 1, 2, 3...)
%

function Y_pred_labels = FuzzyARTMAP_Test(X_a_test, model)

    % Unpack model
    W_a = model.W_a;
    W_ab = model.W_ab;
    alpha = model.alpha;
    
    num_test_samples = size(X_a_test, 1);
    Y_pred_labels = zeros(num_test_samples, 1);
    
    for i = 1:num_test_samples
        I_a = X_a_test(i, :);
        
        % 1. Calculate Choice Function (T_j) for all *learned* categories
        fuzzy_and = min(I_a, W_a);
        norm_W_a = sum(W_a, 2);
        norm_fuzzy_and = sum(fuzzy_and, 2);
        
        T_j = norm_fuzzy_and ./ (alpha + norm_W_a);
        
        % 2. Find Winning Category (J) - "Winner-Take-All"
        [~, J] = max(T_j);
        
        % 3. Get Prediction from Map Field
        prediction_vec = W_ab(J, :); % This is the one-hot encoded prediction
        
        % 4. Convert one-hot vector back to a label
        % find() returns the index of the non-zero element
        pred_label = find(prediction_vec, 1);
        
        if isempty(pred_label)
            % This can happen if a node was somehow not mapped.
            % Assign a default (e.g., '1' for normal, or 0 for 'unknown')
            Y_pred_labels(i) = 1; % Default to 'normal'
        else
            Y_pred_labels(i) = pred_label;
        end
    end
end