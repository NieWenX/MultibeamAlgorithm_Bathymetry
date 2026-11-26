function result = MultibeamEchoSimulation_Fast(dataFile, opts)
%MULTIBEAMECHOSIMULATION_FAST Fast full-array AD echo simulation.
%
% The direct implementation evaluates every scatterer waveform at every
% sample. This version first accumulates a delayed scatterer impulse response
% for each receive element, then performs one FFT convolution with the
% common LFM pulse per receive block. The resulting signal is real RF data
% sampled at param.fs, ready for an ADC quantizer or downstream processing.
%
% Example:
%   opts = struct('RmaxM',40,'rxBlock',8,'quantize',true);
%   meta = MultibeamEchoSimulation_Fast([],opts);
%
% The simulated samples are written to a MAT v7.3 file as receive_sig_sim
% with size [receive_channels x samples]. Set returnSamples=true only for
% smaller test runs.

if nargin < 1 || isempty(dataFile)
    here = fileparts(mfilename('fullpath'));
    dataFile = fullfile(here, ...
        'data_lfm_20261030_int16_0deg_offset0um_lambda0um.mat');
end
if nargin < 2 || isempty(opts)
    opts = struct;
end

opts = setDefault(opts, 'RmaxM', 40);
opts = setDefault(opts, 'rxBlock', 8);
if ~isfield(opts, 'outputFile')
    opts.outputFile = fullfile(fileparts(dataFile), 'simulated_ad_echo.mat');
end
opts = setDefault(opts, 'returnSamples', false);
opts = setDefault(opts, 'maxSamples', []);
opts = setDefault(opts, 'quantize', false);
opts = setDefault(opts, 'adcBits', 14);
opts = setDefault(opts, 'adcVpp', 2);
opts = setDefault(opts, 'adcInputScale', 1);
opts = setDefault(opts, 'plot', false);
opts = setDefault(opts, 'rxAngleDeg', 100);

if ~isfile(dataFile)
    error('Data file does not exist: %s', dataFile);
end
S = load(dataFile, 'param', 'scat');
param = S.param;
scat = S.scat;

C = param.C;
fc = param.fc;
fs = param.fs;
Tp = param.tp;
B = param.B;
rxPos = param.receive_array_pos;
txPos = param.send_array_pos;
txCenter = mean(txPos, 1);
nRx = size(rxPos, 1);
nTarget = size(scat.pos, 1);

% ADC sample count. Rmax is a two-way equivalent range.
nSamples = ceil(2 * opts.RmaxM / C * fs);
if ~isempty(opts.maxSamples)
    nSamples = min(nSamples, floor(opts.maxSamples));
end
if nSamples < 1
    error('The requested sample count is empty.');
end

% Use the same centred LFM convention as the original st(t).
nPulse = round(Tp * fs) + 1;
pulseCenter = floor((nPulse - 1) / 2);
tau = ((0:nPulse - 1) - pulseCenter) / fs;
pulse = complex(zeros(nPulse, 1, 'single'));
pulse(abs(tau) <= Tp / 2) = single(exp(1i * pi * (B / Tp) * ...
    tau(abs(tau) <= Tp / 2) .^ 2));

% Delays are computed once for all targets and receive elements.
rxDelay = sqrt(sum((permute(scat.pos, [1 3 2]) - ...
    permute(rxPos, [3 1 2])) .^ 2, 3)) / C;
txDelay = sqrt(sum((scat.pos - txCenter) .^ 2, 2)) / C;
totalDelay = rxDelay + txDelay + scat.random_dealy(:);

% Keep only target/channel returns inside the record and receive opening angle.
targetDelay = totalDelay;
targetStart = targetDelay - Tp / 2;
rxNormals = param.receive_array_normals;
rxVec = permute(scat.pos, [1 3 2]) - permute(rxPos, [3 1 2]);
rxRange = sqrt(sum(rxVec.^2, 3));
rxCos = sum(rxVec .* reshape(rxNormals, 1, nRx, 3), 3) ./ max(rxRange, eps);
rxAngle = acosd(max(-1, min(1, rxCos)));
rxInBeam = rxAngle <= opts.rxAngleDeg / 2;
inWindow = targetStart < (nSamples - 1) / fs;
targetRows = any(inWindow & rxInBeam, 2);
if ~any(targetRows)
    error('No scatterer return falls inside the requested Rmax/opening-angle window.');
end
amp = single(scat.random_amp(:));
targetStart = targetStart(targetRows, :);
targetDelay = targetDelay(targetRows, :);
inWindow = inWindow(targetRows, :);
rxInBeam = rxInBeam(targetRows, :);
amp = amp(targetRows);
ampComplex = amp .* exp(-1i * 2 * pi * fc * targetDelay);
nTargetUsed = nnz(inWindow & rxInBeam);
clear rxVec rxRange rxCos rxAngle;

% Delay impulse response includes the LFM pulse support. A linear
% convolution then produces y(t)=sum amp_k*p(t-delay_k).
hLength = nSamples + nPulse;
nFft = 2 ^ nextpow2(hLength + nPulse - 1);
pulseSpectrum = fft(pulse, nFft);

if opts.returnSamples
    if opts.quantize
        samples = zeros(nRx, nSamples, 'int16');
    else
        samples = zeros(nRx, nSamples, 'single');
    end
else
    samples = [];
end

out = [];
if ~isempty(opts.outputFile)
    out = matfile(opts.outputFile, 'Writable', true);
    if opts.quantize
        out.receive_sig_sim = zeros(nRx, nSamples, 'int16');
    else
        out.receive_sig_sim = zeros(nRx, nSamples, 'single');
    end
end

fprintf('Fast echo simulation: %d targets, %d target/channel returns in window and beam, %d Rx, %d samples.\n', ...
    nTarget, nTargetUsed, nRx, nSamples);

carrier = exp(1i * 2 * pi * fc * ((0:nSamples - 1) / fs)).';
for c0 = 1:opts.rxBlock:nRx
    cIdx = c0:min(c0 + opts.rxBlock - 1, nRx);
    nBlock = numel(cIdx);
    h = zeros(hLength, nBlock, 'single');

    % Accumulate fractional-delay impulses for each receive channel.
    for j = 1:nBlock
        q = targetStart(:, cIdx(j)) * fs;
        q0 = floor(q);
        frac = q - q0;
        i0 = q0 + 1;
        valid0 = inWindow(:, cIdx(j)) & rxInBeam(:, cIdx(j)) & ...
            i0 >= 1 & i0 <= hLength;
        valid1 = inWindow(:, cIdx(j)) & rxInBeam(:, cIdx(j)) & ...
            i0 + 1 >= 1 & i0 + 1 <= hLength;
        if any(valid0)
            h(:, j) = h(:, j) + single(accumarray(i0(valid0), ...
                ampComplex(valid0, cIdx(j)) .* (1 - frac(valid0)), [hLength 1], @sum, single(0)));
        end
        if any(valid1)
            h(:, j) = h(:, j) + single(accumarray(i0(valid1) + 1, ...
                ampComplex(valid1, cIdx(j)) .* frac(valid1), [hLength 1], @sum, single(0)));
        end
    end

    % FFT convolution, then retain the requested ADC record.
    y = ifft(fft(h, nFft, 1) .* pulseSpectrum, [], 1);
    analytic = y(1:nSamples, :);
    rf = real(analytic .* carrier);

    if opts.quantize
        fullScale = 2^(opts.adcBits - 1) - 1;
        code = round(max(-1, min(1, ...
            rf * opts.adcInputScale / (opts.adcVpp / 2))) * fullScale);
        blockOut = int16(code);
    else
        blockOut = single(rf);
    end

    if ~isempty(out)
        out.receive_sig_sim(cIdx, :) = blockOut.';
    end
    if opts.returnSamples
        samples(cIdx, :) = blockOut.';
    end
    fprintf('  Rx %d-%d/%d complete.\n', cIdx(1), cIdx(end), nRx);
end

result = struct;
result.dataFile = dataFile;
result.outputFile = opts.outputFile;
result.param = param;
result.sampleRateHz = fs;
result.nSamples = nSamples;
result.nRx = nRx;
result.nTargets = nTarget;
result.nTargetsUsed = nTargetUsed;
result.samples = samples;
result.quantized = opts.quantize;
result.sampleVariable = 'receive_sig_sim';

if opts.plot && opts.returnSamples
    figure('Name', 'Fast simulated AD echo');
    tMs = (0:nSamples - 1) / fs * 1e3;
    plot(tMs, double(samples(1, :)));
    grid on; xlabel('Time / ms'); ylabel('ADC sample');
    title('Simulated receive channel 1');
end
end

function opts = setDefault(opts, name, value)
if ~isfield(opts, name) || isempty(opts.(name))
    opts.(name) = value;
end
end

