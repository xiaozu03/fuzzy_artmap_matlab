% --- FuzzyARTMAP_Train.m (with Pruning) ---
%
% Implements the Fuzzy ARTMAP training algorithm with age-based pruning.
%
% Inputs:
%   X_a: ARTa inputs (features), complement-coded and scaled [N_samples, M_features]
%   X_b: ARTb inputs (labels), one-hot encoded [N_samples, K_classes]
%   rho_a_baseline: ARTa baseline vigilance (0 to 1)
%   alpha: Choice parameter (e.g., 0.01)
%   beta: Learning rate (0 to 1)
%   P_thresh: Pruning threshold (integer). If 0, pruning is disabled.
%
% Outputs:
%   model: A struct containing the learned weights (W_a, W_b, W_ab)
%   category_growth: A vector tracking the number of categories over time
%

function [model, category_growth] = FuzzyARTMAP_Train(X_a, X_b, rho_a_baseline, alpha, beta, P_thresh)
    
    [num_samples, M_a] = size(X_a); % M_a is feature dimension (e.g., 38)
    [~, K_b] = size(X_b);       % K_b is class dimension (e.g., 5)
    
    % --- Initialize Weights ---
    W_a = ones(1, M_a); 
    W_b = ones(1, K_b); 
    W_ab = zeros(1, K_b);
    
    num_categories = 1; % Start with one uncommitted node
    
    % --- NEW: Initialize category age tracker ---
    category_age = zeros(1, 1); 
    
    % --- Evaluation Tracking ---
    category_growth = zeros(num_samples, 1);
    
    % --- Main Training Loop ---
    for i = 1:num_samples
        I_a = X_a(i, :); % Current feature vector
        I_b = X_b(i, :); % Current label vector
        
        % Reset ARTa vigilance to baseline
        rho_a = rho_a_baseline;
        
        % --- NEW: Increment age of all categories ---
        category_age = category_age + 1;
        
        % --- ARTa Category Search Loop ---
        while true 
            % 1. Calculate Choice Function (T_j)
            fuzzy_and = min(I_a, W_a);
            norm_W_a = sum(W_a, 2);
            norm_fuzzy_and = sum(fuzzy_and, 2);
            
            T_j = norm_fuzzy_and ./ (alpha + norm_W_a);
            
            % 2. Find Winning Category (J)
            [~, sorted_indices] = sort(T_j, 'descend');
            
            match_found = false;
            for j = 1:length(sorted_indices)
                J = sorted_indices(j); 
                
                % 3. ARTa Vigilance Test
                match_value = norm_fuzzy_and(J) / sum(I_a);
                
                if match_value >= rho_a
                    % 4. Map Field Check
                    prediction_vec = W_ab(J, :);
                    
                    if all(prediction_vec == 0)
                        match_found = true;
                    else
                        if dot(prediction_vec, I_b) > 0
                            match_found = true;
                        else
                            % ** MATCH TRACKING **
                            rho_a = match_value + 1e-6; 
                            break; 
                        end
                    end
                    
                else
                    continue;
                end
                
                if match_found
                    % --- 5. Update Weights (Resonance) ---
                    W_a(J, :) = (1 - beta) * W_a(J, :) + beta * fuzzy_and(J, :);
                    fuzzy_and_b = min(I_b, W_b(J, :));
                    W_b(J, :) = (1 - beta) * W_b(J, :) + beta * fuzzy_and_b;
                    W_ab(J, :) = I_b;
                    
                    % --- NEW: Reset age of winning category ---
                    category_age(J) = 0;
                    
                    break; 
                end
            end % End of category search
            
            if match_found
                break;
            end
            
            % --- 6. No matching category found (or all failed) ---
            num_categories = num_categories + 1;
            
            W_a(num_categories, :) = I_a;
            W_b(num_categories, :) = I_b;
            W_ab(num_categories, :) = I_b;
            
            % --- NEW: Initialize age for new category ---
            category_age(num_categories) = 0;
            
            break;
            
        end % End of 'while true'
        
        % --- NEW: 7. Pruning Step ---
        if P_thresh > 0 % Only prune if threshold is set
            
            % Find categories older than the threshold
            indices_to_prune = find(category_age > P_thresh);
            
            if ~isempty(indices_to_prune)
                % Prune the weights and age vector
                W_a(indices_to_prune, :) = [];
                W_b(indices_to_prune, :) = [];
                W_ab(indices_to_prune, :) = [];
                category_age(indices_to_prune) = [];
                
                % Update the total category count
                num_categories = size(W_a, 1);
            end
        end
        % --- END NEW SECTION ---

        % Record category growth
        category_growth(i) = num_categories;
        
    end % End of sample loop
    
    % --- Package model for output ---
    model.W_a = W_a;
    model.W_b = W_b;
    model.W_ab = W_ab;
    model.num_categories = num_categories;
    model.alpha = alpha;
end