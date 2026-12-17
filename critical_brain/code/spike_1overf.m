function [freqs, psd, slope] = spike_1overf(spikes, fs,window,frequencies)
    % spikes: nNeurons x nTimepoints (0/1)
    % fs: sampling frequency of recording (Hz)

    % ----------------------------------------------------
    % 1. Smooth the spikes (Gaussian)
    % ----------------------------------------------------
    % window = window/1000; %converting from ms to seconds
    % sigma = window * fs;
    % t = -3*sigma : 3*sigma;
    % gauss = exp(-(t.^2) / (2*sigma^2));
    % gauss = gauss / sum(gauss);
    % 
    % smooth_spikes = conv2(spikes, gauss);
    % pop = mean(smooth_spikes, 1);

    
    smooth_spikes = coarse_grain_spikes(spikes,window,false);
    pop = mean(smooth_spikes, 1);
    %spike_instpector(smooth_spikes,1000)
    % ----------------------------------------------------
    % 2. Power spectrum via Welch
    % ----------------------------------------------------
    nfft = 2^nextpow2(length(pop));
    [psd, freqs] = pwelch(pop, fs*2, fs, nfft, fs);

    % ----------------------------------------------------
    % 3. Fit the 1/f slope (log–log)
    % ----------------------------------------------------
    fmin = frequencies(1);
    fmax = frequencies(2);
    idx = freqs >= fmin & freqs <= fmax;

    logf = log10(freqs(idx));
    logp = log10(psd(idx));

    [p,gof] = polyfit(logf, logp, 1);
    slope = p(1);

    % ----------------------------------------------------
    % 4. Plot
    % ----------------------------------------------------
    figure;
    loglog(freqs, psd, 'k'); hold on;
    loglog(freqs(idx), 10.^(polyval(p, logf)), 'r', 'LineWidth', 2);
    xlabel('Frequency (Hz)');
    ylabel('Power');
    title(sprintf('1/f Slope = %.2f,R2 = %.3f', slope,gof.rsquared));
    grid on;
end