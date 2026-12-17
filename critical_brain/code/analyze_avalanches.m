function avalanche_results = analyze_avalanches(spike_matrix, plot_flag)
% ANALYZE_AVALANCHES Extract neuronal avalanche statistics and size–duration scaling.
%
% INPUT:
%   spike_matrix : n_neurons × n_timebins (0/1)
%   plot_flag    : true/false
%
% OUTPUT:
%   avalanche_results : struct with fields:
%       .sizes
%       .durations
%       .size_dist
%       .duration_dist
%       .tau_size
%       .tau_duration
%       .gamma_SD        % scaling exponent between size and duration
%       .fit_SD_line     % fitted line for plotting

    if nargin < 2
        plot_flag = true;
    end

    %% ---------------------------------------------------------------
    % 1. Population activity
    %% ---------------------------------------------------------------
    pop = sum(spike_matrix, 1);

    %% ---------------------------------------------------------------
    % 2. Detect avalanches
    %% ---------------------------------------------------------------
    is_active = pop > 0;
    transitions = diff([0 is_active 0]);

    avalanche_starts = find(transitions == 1);
    avalanche_ends   = find(transitions == -1) - 1;

    n_avalanches = numel(avalanche_starts);

    sizes = zeros(n_avalanches,1);
    durations = zeros(n_avalanches,1);

    %% ---------------------------------------------------------------
    % 3. Compute size + duration (linked per avalanche)
    %% ---------------------------------------------------------------
    for k = 1:n_avalanches
        s = avalanche_starts(k);
        e = avalanche_ends(k);

        durations(k) = e - s + 1;
        sizes(k)     = sum(pop(s:e));
    end

    avalanche_results.sizes = sizes;
    avalanche_results.durations = durations;

    %% ---------------------------------------------------------------
    % 4. Histograms
    %% ---------------------------------------------------------------
    [size_counts, size_edges] = histcounts(sizes, 'BinMethod','integers');
    [duration_counts, duration_edges] = histcounts(durations, 'BinMethod','integers');

    size_values = size_edges(1:end-1);
    duration_values = duration_edges(1:end-1);

    avalanche_results.size_dist = {size_values, size_counts};
    avalanche_results.duration_dist = {duration_values, duration_counts};

    %% ---------------------------------------------------------------
    % 5. Fit power laws for size and duration separately
    %% ---------------------------------------------------------------
    validS = size_counts > 0 & size_values > 0;
    pS = polyfit(log(size_values(validS)), log(size_counts(validS)), 1);
    tau_size = -pS(1);
    avalanche_results.tau_size = tau_size;
    fit_size_y = exp(polyval(pS, log(size_values(validS))));

    validD = duration_counts > 0 & duration_values > 0;
    pD = polyfit(log(duration_values(validD)), log(duration_counts(validD)), 1);
    tau_duration = -pD(1);
    avalanche_results.tau_duration = tau_duration;
    fit_dur_y = exp(polyval(pD, log(duration_values(validD))));


    %% ---------------------------------------------------------------
    % 6. *** NEW *** Size–Duration Scaling (linked pairs)
    %% ---------------------------------------------------------------

    validPairs = sizes > 0 & durations > 0;

    logS = log(sizes(validPairs));
    logD = log(durations(validPairs));

    p_SD = polyfit(logD, logS, 1);   % log(S) = gamma*log(D) + c
    gamma_SD = p_SD(1);

    avalanche_results.gamma_SD = gamma_SD;

    % Create fitted line for plotting
    D_plot = linspace(min(logD), max(logD), 100);
    S_fit  = polyval(p_SD, D_plot);
    avalanche_results.fit_SD_line = [D_plot; S_fit];

    %% ---------------------------------------------------------------
    % 7. Plot
    %% ---------------------------------------------------------------
    if plot_flag
        figure;

        % ---- Size distribution ----
        subplot(3,1,1)
        loglog(size_values, size_counts, 'o'); hold on;
        loglog(size_values(validS), fit_size_y, 'r-', 'LineWidth', 2);
        xlabel('Avalanche size');
        ylabel('Count');
        title(sprintf('Size distribution (tau = %.2f)', tau_size));
        grid on;

        % ---- Duration distribution ----
        subplot(3,1,2)
        loglog(duration_values, duration_counts, 'o'); hold on;
        loglog(duration_values(validD), fit_dur_y, 'r-', 'LineWidth', 2);
        xlabel('Avalanche duration');
        ylabel('Count');
        title(sprintf('Duration distribution (alpha = %.2f)', tau_duration));
        grid on;

        % ---- Size–Duration scaling (linked pairs) ----
        subplot(3,1,3)
        loglog(durations(validPairs), sizes(validPairs), 'ko'); hold on;
        loglog(exp(D_plot), exp(S_fit), 'r-', 'LineWidth', 2);
        xlabel('Duration D');
        ylabel('Size S');
        title(sprintf('Size–Duration Scaling (gamma = %.2f)', gamma_SD));
        grid on;
    end

end