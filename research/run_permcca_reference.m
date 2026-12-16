% Run the pinned, unmodified author implementation with supplied permutations.
args = argv();
addpath(args{3});
inputs = load(args{1});
number_cases = size(inputs.X, 3);
number_roots = min(size(inputs.X, 2), size(inputs.Y, 2));
pvalues = zeros(number_cases, number_roots);
roots = zeros(number_cases, number_roots);
source_path = which('permcca');
version_string = version();
for j = 1:number_cases
    rand('state', double(inputs.seeds(j)));
    randn('state', double(inputs.seeds(j)));
    % Capture progress messages without changing any line of permcca.m.
    captured = evalc('[p, r] = permcca(inputs.X(:,:,j), inputs.Y(:,:,j), size(inputs.Pset,2), [], [], [], true, inputs.Pset(:,:,j));');
    pvalues(j,:) = p;
    roots(j,:) = r;
end
save('-mat7-binary', args{2}, 'pvalues', 'roots', 'source_path', 'version_string');
