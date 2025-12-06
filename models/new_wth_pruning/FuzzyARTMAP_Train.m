% --- FuzzyARTMAP_Train.m (Option for Continue Training) ---


% --- UPDATED FUNCTION SIGNATURE ---
function [model_out, category_growth] = FuzzyARTMAP_Train(X_a, X_b, rho_a_baseline, alpha, beta, P_thresh, model_in)
    
    [num_samples, M_a] = size(X_a); 
    [~, K_b] = size(X_b);       
    
    % --- NEW: Check if we are continuing from an existing model ---
    if nargin < 7 || isempty(model_in)
        fprintf('Initializing new model weights.\n');
        W_a = ones(1, M_a); 
        W_b = ones(1, K_b); 
        W_ab = zeros(1, K_b);
        category_age = zeros(1, 1); 
        num_categories = 1; 
        
    else

        fprintf('Loading existing model for incremental learning.\n');
        W_a = model_in.W_a;
        W_b = model_in.W_b;
        W_ab = model_in.W_ab;
        num_categories = model_in.num_categories;
        
        % Check for pruning module
        if isfield(model_in, 'category_age')
            category_age = model_in.category_age;
        else
            category_age = zeros(num_categories, 1);
        end
        
        % Check for weight dimension mismatch
        if size(W_a, 2) ~= M_a
            error('Model-data mismatch: Model was trained with %d features, but new data has %d.', ...
                  size(W_a, 2), M_a);
        end
    end
    
    
    % --- Evaluation Tracking ---
    % We track growth *during this batch*
    category_growth = zeros(num_samples, 1);
    
    % --- Main Training Loop (This part is unchanged) ---
    for i = 1:num_samples
        I_a = X_a(i, :); 
        I_b = X_b(i, :); 
        
        rho_a = rho_a_baseline;
        category_age = category_age + 1;
        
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
                    % 5. Update Weights
                    W_a(J, :) = (1 - beta) * W_a(J, :) + beta * fuzzy_and(J, :);
                    fuzzy_and_b = min(I_b, W_b(J, :));
                    W_b(J, :) = (1 - beta) * W_b(J, :) + beta * fuzzy_and_b;
                    W_ab(J, :) = I_b;
                    category_age(J) = 0;
                    
                    break; 
                end
            end % End category search
            
            if match_found
                break;
            end
            
            % 6. Create new category
            num_categories = num_categories + 1;
            W_a(num_categories, :) = I_a;
            W_b(num_categories, :) = I_b;
            W_ab(num_categories, :) = I_b;
            category_age(num_categories) = 0;
            
            break;
            
        end % End 'while true'
        
        % 7. Pruning Step
        if P_thresh > 0
            indices_to_prune = find(category_age > P_thresh);
            if ~isempty(indices_to_prune)
                W_a(indices_to_prune, :) = [];
                W_b(indices_to_prune, :) = [];
                W_ab(indices_to_prune, :) = [];
                category_age(indices_to_prune) = [];
                num_categories = size(W_a, 1);
            end
        end

        category_growth(i) = num_categories;
        
    end % End sample loop
    
    % --- Package model for output ---
    model_out.W_a = W_a;
    model_out.W_b = W_b;
    model_out.W_ab = W_ab;
    model_out.num_categories = num_categories;
    model_out.alpha = alpha;
    model_out.category_age = category_age; % Store the age vector
end