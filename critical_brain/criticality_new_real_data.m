%% Criticality from Real Data
% Choose which real dataset to analyze:
%   "culture"    -> Culture24DIV23.mat
%   "spike_data" -> 150630_SpikeData.dat

clearvars -except dataset_choice analysis_bin_ms
close all
clc

if ~exist('dataset_choice', 'var')
    dataset_choice = "culture";
end

if ~exist('analysis_bin_ms', 'var')
    analysis_bin_ms = 1;
end

script_dir = fileparts(mfilename('fullpath'));

[population_activity, dataset_label] = load_real_population_activity( ...
    dataset_choice, analysis_bin_ms, script_dir);
[size_distribution, duration_distribution] = compute_avalanche_distributions(population_activity);

fprintf('Dataset: %s\n', dataset_label);
fprintf('Analysis bin width: %.2f ms\n', analysis_bin_ms);
fprintf('Number of avalanches found: %d\n', numel(size_distribution.raw_values));

%% Avalanche Size Distribution
figure('Color', 'w', 'Name', 'Avalanche size distribution');
subplot(1, 2, 1)
plot(size_distribution.x, size_distribution.counts, 'ko', ...
    'MarkerFaceColor', [0.2 0.4 0.7])
xlabel('Avalanche size')
ylabel('Frequency')
title('Size distribution')
grid on
fitRange = [1 30]

valid_size = size_distribution.counts > 0 & ...
    size_distribution.x >= fitRange(1) & size_distribution.x <= fitRange(2);
size_x_fit = size_distribution.x(valid_size);
size_y_fit = size_distribution.counts(valid_size);
if numel(size_x_fit) < 2
    error('Size fitRange must contain at least two non-zero points.');
end
size_fit_coefficients = polyfit(log10(size_x_fit), log10(size_y_fit), 1);
size_fit_curve = 10 .^ polyval(size_fit_coefficients, log10(size_x_fit));
size_tau = -size_fit_coefficients(1);

subplot(1, 2, 2)
loglog(size_distribution.x(size_distribution.counts > 0), ...
    size_distribution.counts(size_distribution.counts > 0), ...
    'ko', 'MarkerFaceColor', [0.2 0.4 0.7])
hold on
loglog(size_x_fit, size_y_fit, 'ro', 'MarkerFaceColor', 'r')
loglog(size_x_fit, size_fit_curve, 'r-', 'LineWidth', 2)
xlabel('Avalanche size')
ylabel('Frequency')
title(sprintf('%s | size exponent = %.3f', dataset_label, size_tau))
legend('All data', 'Fit range', 'Fit', 'Location', 'southwest')
grid on

fprintf('Size exponent tau = %.3f\n', size_tau);

%% Avalanche Duration Distribution
figure('Color', 'w', 'Name', 'Avalanche duration distribution');
subplot(1, 2, 1)
plot(duration_distribution.x, duration_distribution.counts, 'ko', ...
    'MarkerFaceColor', [0.2 0.4 0.7])
xlabel(sprintf('Avalanche duration (%g ms bins)', analysis_bin_ms))
ylabel('Frequency')
title('Duration distribution')
grid on

fitRange = [1 15]

valid_duration = duration_distribution.counts > 0 & ...
    duration_distribution.x >= fitRange(1) & duration_distribution.x <= fitRange(2);
duration_x_fit = duration_distribution.x(valid_duration);
duration_y_fit = duration_distribution.counts(valid_duration);
if numel(duration_x_fit) < 2
    error('Duration fitRange must contain at least two non-zero points.');
end
duration_fit_coefficients = polyfit(log10(duration_x_fit), log10(duration_y_fit), 1);
duration_fit_curve = 10 .^ polyval(duration_fit_coefficients, log10(duration_x_fit));
duration_alpha = -duration_fit_coefficients(1);

subplot(1, 2, 2)
loglog(duration_distribution.x(duration_distribution.counts > 0), ...
    duration_distribution.counts(duration_distribution.counts > 0), ...
    'ko', 'MarkerFaceColor', [0.2 0.4 0.7])
hold on
loglog(duration_x_fit, duration_y_fit, 'ro', 'MarkerFaceColor', 'r')
loglog(duration_x_fit, duration_fit_curve, 'r-', 'LineWidth', 2)
xlabel(sprintf('Avalanche duration (%g ms bins)', analysis_bin_ms))
ylabel('Frequency')
title(sprintf('%s | duration exponent = %.3f', dataset_label, duration_alpha))
legend('All data', 'Fit range', 'Fit', 'Location', 'southwest')
grid on

fprintf('Duration exponent alpha = %.3f\n', duration_alpha);
