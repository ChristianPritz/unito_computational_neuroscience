function plot_distribution_panels(distribution, x_label_text, dataset_label)

    subplot(1, 2, 1)
    plot(distribution.x, distribution.counts, 'ko', ...
        'MarkerFaceColor', [0.2 0.4 0.7])
    xlabel(x_label_text)
    ylabel('Frequency')
    title('Linear axes')
    grid on

    subplot(1, 2, 2)
    loglog(distribution.x_fit, distribution.counts_fit, 'ko', ...
        'MarkerFaceColor', [0.2 0.4 0.7])
    hold on
    loglog(distribution.x_fit, distribution.fit_counts, 'r-', 'LineWidth', 2)
    xlabel(x_label_text)
    ylabel('Frequency')
    title(sprintf('%s | exponent = %.3f', dataset_label, distribution.exponent))
    legend('Data', 'Fit', 'Location', 'southwest')
    grid on
end
