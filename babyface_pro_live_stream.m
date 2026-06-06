% Live audio streaming and heart-rate estimation from a RME Babyface Pro device.
% Requires MATLAB with Audio Toolbox and DSP System Toolbox.
%
% Usage:
%   1. Connect your Babyface Pro (or compatible audio interface).
%   2. Update `deviceName` below to match your system audio device list.
%   3. Run this script in MATLAB.

clear scope;

Fs = 44100;                  % Sample rate (matches Babyface Pro hardware rate)
frameLength = 1024;          % Number of samples per frame
low_cutoff = 0.1;            % Bandpass low end (Hz)
high_cutoff = 10;            % Bandpass high end (Hz)
filter_order = 2;
inputGain = 1;               % Software gain multiplier

bufferDuration = 20;         % Seconds of data used for heart-rate estimation
buffer = [];
minPeakHeight = 0.0002 * inputGain;
minPeakDistance = 0.5;       % Minimum peak spacing in seconds
minPeakProminence = 0.00005 * inputGain;
peakRegularityThreshold = 0.45;
noiseAmplitudeThreshold = 0.0003 * inputGain;
noiseWindowDuration = 2;
lowAmplitudeNoiseThreshold = 0.00005 * inputGain;
lowAmplitudeWindowDuration = 2;

Wn = [low_cutoff high_cutoff] / (Fs / 2);
[b, a] = butter(filter_order, Wn, 'bandpass');

deviceName = 'Babyface Pro';  % Update to match audioDeviceReader device list

if ismember(deviceName, {'3_Left', '3_Right'})
    numChannels = 1;
    channelNames = {'Mic'};
else
    numChannels = 2;
    channelNames = {'Left', 'Right'};
end

deviceReader = audioDeviceReader(...
    'SampleRate', Fs, ...
    'SamplesPerFrame', frameLength, ...
    'Device', deviceName, ...
    'NumChannels', numChannels);

scope = timescope(...
    'NumInputPorts', 1, ...
    'SampleRate', Fs, ...
    'TimeSpan', 5, ...
    'BufferLength', Fs * 2, ...
    'YLimits', [-0.3e-2, 0.3e-2], ...
    'Title', 'Filtered Audio Signal - Heart Rate: Initializing...', ...
    'ChannelNames', channelNames, ...
    'ShowGrid', true);

disp("Recording and filtering in real time... Close the scope window or press Ctrl+C to stop.");

frameCount = 0;
try
    while true
        x = inputGain * double(deviceReader());
        y = filter(b, a, x);

        if numChannels == 2
            y_mono = y(:, 2);
        else
            y_mono = y;
        end

        buffer = [buffer; y_mono];
        maxBufferLength = bufferDuration * Fs;
        if length(buffer) > maxBufferLength
            buffer = buffer(end - maxBufferLength + 1:end);
        end

        noiseWindowLength = min(noiseWindowDuration * Fs, length(buffer));
        avgAmplitude = mean(abs(buffer(end - noiseWindowLength + 1:end)));
        isAmplitudeNoise = avgAmplitude > noiseAmplitudeThreshold;

        lowAmplitudeWindowLength = min(lowAmplitudeWindowDuration * Fs, length(buffer));
        avgLowAmplitude = mean(abs(buffer(end - lowAmplitudeWindowLength + 1:end)));
        isLowAmplitudeNoise = avgLowAmplitude < lowAmplitudeNoiseThreshold;

        frameCount = frameCount + 1;
        if frameCount >= 10 && length(buffer) >= 2 * Fs
            frameCount = 0;

            [pks, locs] = findpeaks(-buffer, ...
                'MinPeakHeight', minPeakHeight, ...
                'MinPeakDistance', round(minPeakDistance * Fs), ...
                'MinPeakProminence', minPeakProminence);

            if isAmplitudeNoise
                titleStr = 'Filtered Audio Signal - Heart Rate: NOISE (amplitude out of range)';
            elseif isLowAmplitudeNoise
                titleStr = 'Filtered Audio Signal - Heart Rate: NOISE (no signal)';
            elseif length(pks) >= 10
                peakIntervals = diff(locs) / Fs;
                avgInterval = mean(peakIntervals);
                stdInterval = std(peakIntervals);
                regularityRatio = stdInterval / avgInterval;
                avgProminence = mean(pks);

                if regularityRatio < peakRegularityThreshold && avgProminence > minPeakProminence
                    heartRate = 60 / avgInterval;
                    if heartRate >= 30 && heartRate <= 200
                        titleStr = sprintf('Filtered Audio Signal - Heart Rate: %.0f BPM', heartRate);
                    else
                        titleStr = 'Filtered Audio Signal - Heart Rate: NOISE (out of range)';
                    end
                else
                    titleStr = 'Filtered Audio Signal - Heart Rate: NOISE (irregular/weak)';
                end
            else
                titleStr = 'Filtered Audio Signal - Heart Rate: Collecting data...';
            end

            scope.Title = titleStr;
        end

        scope(y);
    end
catch ME
    disp("Stopped: " + ME.identifier + " | " + ME.message);
end

release(deviceReader);
clear scope;
