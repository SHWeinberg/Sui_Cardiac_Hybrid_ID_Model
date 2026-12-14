function hj = ord11_hj(V, dt)
%ORD11_HJ ORd11 INa availability (0.99 hf + 0.01 hs) * j for each row of V.
%   hj = ORD11_HJ(V, dt) integrates the gates hf, hs and j with Rush-Larsen
%   steps dt (ms) under the voltage traces V (N x Nt, mV), starting at the
%   steady state of V(:,1).  hj(:,n) is the value before V(:,n) is applied
%   (the convention of the training data).
N = size(V,1); Nt = size(V,2); hj = zeros(N, Nt);
hss = @(v) 1 ./ (1 + exp((v + 82.90) / 6.086));
thf = @(v) 1 ./ (1.432e-5 * exp(-(v + 1.196) / 6.285) + 6.149 * exp((v + 0.5096) / 20.27));
ths = @(v) 1 ./ (0.009794 * exp(-(v + 17.95) / 28.05) + 0.3343 * exp((v + 5.730) / 56.66));
tj  = @(v) 2.038 + 1 ./ (0.02136 * exp(-(v + 100.6) / 8.281) + 0.3052 * exp((v + 0.9941) / 38.45));
v0 = V(:,1); hf = hss(v0); hs = hf; j = hf;
for n = 1:Nt
    hj(:,n) = (0.99*hf + 0.01*hs) .* j;
    v = V(:,n); H = hss(v);
    hf = H - (H - hf) .* exp(-dt ./ thf(v));
    hs = H - (H - hs) .* exp(-dt ./ ths(v));
    j  = H - (H - j)  .* exp(-dt ./ tj(v));
end
end
