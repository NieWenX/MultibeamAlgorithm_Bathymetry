function result = detect_bottom_edge_image(beam_data, focus_r, beam_angle, opts)
%DETECT_BOTTOM_EDGE_IMAGE Track a continuous bottom edge in a sparse image.
%
% beam_data is the filtered range-angle image. It can be real or complex;
% its magnitude is used as the DP score. Zero-valued pixels are treated as
% unavailable samples and are excluded from the dynamic-programming path.
%
% The returned result.row is one row index for every angle. For angle
% columns without any nonzero input, the row is interpolated from the
% neighbouring valid columns and result.validAngle is false.

if nargin < 4 || isempty(opts)
    opts = struct;
end
opts = setDefault(opts,'maxJump',8);          % range cells per angle cell
opts = setDefault(opts,'smoothPenalty',0.5);  % curvature penalty
opts = setDefault(opts,'minSignal',0);        % zero means A > 0 is valid
opts = setDefault(opts,'plot',false);

focus_r = double(focus_r(:));
beam_angle = double(beam_angle(:).');
A = double(abs(beam_data));
if ~isequal(size(A),[numel(focus_r),numel(beam_angle)])
    error('beam_data must have size [numel(focus_r), numel(beam_angle)].');
end

[nRange,nAngle] = size(A);
score = A;
valid = isfinite(score) & score > opts.minSignal;
valid_col = any(valid,1);
active_col = find(valid_col);

% No nonzero filtered response: return a well-defined empty result.
if isempty(active_col)
    edge_row = nan(1,nAngle);
    edge_range = nan(nAngle,1);
    edge_y = edge_range .* sind(beam_angle(:));
    edge_z = -edge_range .* cosd(beam_angle(:));
    edge_depth = edge_range .* cosd(beam_angle(:));
    result = makeResult(edge_range,edge_y,edge_z,edge_depth,edge_row,...
        nan(1,nAngle),false(1,nAngle),score,valid,opts,beam_angle,focus_r);
    return;
end

% Run DP only over columns containing filtered samples. This prevents an
% all-zero column from deciding the path. A gap of several columns permits
% a proportionally larger total row displacement.
nActive = numel(active_col);
dp = -inf(nRange,nActive);
parent = zeros(nRange,nActive,'uint32');
first_col = active_col(1);
dp(valid(:,first_col),1) = score(valid(:,first_col),first_col);

for k = 2:nActive
    col = active_col(k);
    prev_col = active_col(k-1);
    col_step = max(1,col-prev_col);
    jump = min(nRange-1,max(1,round(opts.maxJump*col_step)));
    current_rows = find(valid(:,col));
    for jj = 1:numel(current_rows)
        ir = current_rows(jj);
        lo = max(1,ir-jump);
        hi = min(nRange,ir+jump);
        prev = (lo:hi).';
        cost = dp(lo:hi,k-1) - ...
            opts.smoothPenalty*(prev-ir).^2/max(col_step,1);
        [best,local] = max(cost);
        if isfinite(best)
            dp(ir,k) = score(ir,col) + best;
            parent(ir,k) = uint32(lo+local-1);
        end
    end
end

% Pick the best reachable endpoint. If a disconnected component exists,
% backtrack from its last reachable column instead of returning zeros.
[lastScore,lastRow] = max(dp(:,nActive));
if ~isfinite(lastScore)
    [~,idx] = max(score(:,active_col(end)) .* valid(:,active_col(end)));
    lastRow = max(1,idx);
end

edge_active = zeros(1,nActive);
edge_active(nActive) = lastRow;
for k = nActive-1:-1:1
    p = parent(edge_active(k+1),k+1);
    if p == 0
        col = active_col(k);
        rows = find(valid(:,col));
        [~,q] = max(score(rows,col));
        edge_active(k) = rows(q);
    else
        edge_active(k) = double(p);
    end
end

% Put the path back on the original angle grid. Only active columns are
% direct detections; values in zero-only columns are interpolated and are
% marked invalid in result.validAngle.
all_col = 1:nAngle;
if nActive == 1
    edge_row = repmat(edge_active(1),1,nAngle);
else
    edge_row = interp1(active_col,edge_active,all_col,'linear','extrap');
end
edge_row = round(min(max(edge_row,1),nRange));
edge_row(active_col) = edge_active;

edge_range = focus_r(edge_row).';
angle_col = beam_angle(:);
edge_y = edge_range .* sind(angle_col);
edge_z = -edge_range .* cosd(angle_col);
edge_depth = edge_range .* cosd(angle_col);
edge_depth(cosd(angle_col) <= 0) = NaN;

pathScore = nan(1,nAngle);
pathScore(active_col) = score(sub2ind([nRange,nAngle],edge_active,active_col));

result = makeResult(edge_range,edge_y,edge_z,edge_depth,edge_row,...
    pathScore,valid_col,score,valid,opts,beam_angle,focus_r);
end

function result = makeResult(edge_range,edge_y,edge_z,edge_depth,edge_row,...
    pathScore,validAngle,score,valid,opts,beam_angle,focus_r)
result = struct;
result.range = edge_range;
result.y = edge_y;
result.z = edge_z;
result.depth = edge_depth;
result.row = edge_row;
result.pathScore = pathScore;
result.validAngle = validAngle;
result.edgeMap = valid;
result.score = score;

if opts.plot
    figure('Name','Bottom edge tracking');
    imagesc(beam_angle,focus_r,score);
    axis xy; colorbar; hold on;
    plot(beam_angle,edge_range,'r-','LineWidth',1.5);
    xlabel('Beam angle / deg');
    ylabel('Range / m');
    title('Tracked bottom edge');
end
end

function opts = setDefault(opts,name,value)
if ~isfield(opts,name) || isempty(opts.(name))
    opts.(name) = value;
end
end

