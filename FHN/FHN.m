clc
clear all


x = linspace(0,1,100);
t = linspace(0,20,500);

m = 0; 
sol = pdepe(m,@pdefun,@pdeic,@pdebc,x,t);


u1 = sol(:,:,1);
u2 = sol(:,:,2);
step_x = 10;  
step_t = 5;     

u1_small = u1(1:step_t:end, 1:step_x:end);
u2_small = u2(1:step_t:end, 1:step_x:end);
x_small = x(1:step_x:end);
t_small = t(1:step_t:end);

noise_level = 0.05;  
u1_std = std(u1_small(:));
u1_small = u1_small + noise_level * u1_std * randn(size(u1_small));
u2_std = std(u2_small(:));
u2_small = u2_small + noise_level * u2_std * randn(size(u2_small));

[X_grid, T_grid] = meshgrid(x_small, t_small);

energy_threshold = 0.98;  
fprintf('================= 对 u1 的时空分离 FFT 分析 =================\n');
print_time_space_fft(u1_small, t_small, x_small, 'u1', energy_threshold);
fprintf('\n================= 对 u2 的时空分离 FFT 分析 =================\n');
print_time_space_fft(u2_small, t_small, x_small, 'u2', energy_threshold);


function print_time_space_fft(U, t, x, label_str, energy_threshold)

    Nt = numel(t);
    Nx = numel(x);
    dt = t(2) - t(1);
    dx = x(2) - x(1);
    Fs_t = 1/dt;               
    Fs_x = 1/dx;               
    df_t = Fs_t / Nt;           
    dk_x = Fs_x / Nx;           

    Ut = fft(U, [], 1);                
    Pt = abs(Ut).^2;                    
    Pt_sum = sum(Pt, 2);                
    [Pt_pos, f_axis] = one_sided_energy(Pt_sum(:).', Nt, Fs_t);

    [Pt_sorted, idx_sorted_t] = sort(Pt_pos, 'descend');
    cum_t = cumsum(Pt_sorted) / sum(Pt_pos);
    n_keep_t = find(cum_t >= energy_threshold, 1, 'first');
    keep_idx_t = idx_sorted_t(1:n_keep_t);
    dominant_freqs = f_axis(keep_idx_t);
    dominant_energy_frac_t = Pt_sorted(1:n_keep_t) / sum(Pt_pos);

    Ux = fft(U, [], 2);                
    Px = abs(Ux).^2;                  
    Px_sum = sum(Px, 1);               
    [Px_pos, kx_cyc] = one_sided_energy(Px_sum, Nx, Fs_x);
    kx_rad = 2*pi*kx_cyc;              

    [Px_sorted, idx_sorted_x] = sort(Px_pos, 'descend');
    cum_x = cumsum(Px_sorted) / sum(Px_pos);
    n_keep_x = find(cum_x >= energy_threshold, 1, 'first');
    keep_idx_x = idx_sorted_x(1:n_keep_x);
    dominant_k_cyc = kx_cyc(keep_idx_x);
    dominant_k_rad = kx_rad(keep_idx_x);
    dominant_energy_frac_x = Px_sorted(1:n_keep_x) / sum(Px_pos);

    fprintf('%s: Nt = %d, Nx = %d\n', label_str, Nt, Nx);
    fprintf('时间采样: dt = %.6f, Fs_t = %.6f Hz, df_t = %.6f Hz\n', dt, Fs_t, df_t);
    fprintf('空间采样: dx = %.6f, Fs_x = %.6f cyc/m, dk_x = %.6f cyc/m\n\n', dx, Fs_x, dk_x);

    fprintf('—— 时间方向（沿 t）主频分量（覆盖 ≥ %.2f%% 能量）——\n', 100*energy_threshold);
    fprintf('主分量数量: %d\n', n_keep_t);
    fprintf('%-12s  %-14s\n', '频率(Hz)', '能量占比(%)');
    for ii = 1:n_keep_t
        fprintf('%-12.6f  %-14.6f\n', dominant_freqs(ii), 100*dominant_energy_frac_t(ii));
    end
    fprintf('累计能量(%%): %.6f\n\n', 100*cum_t(n_keep_t));

    fprintf('—— 空间方向（沿 x）主波数分量（覆盖 ≥ %.2f%% 能量）——\n', 100*energy_threshold);
    fprintf('主分量数量: %d\n', n_keep_x);
    fprintf('%-12s  %-14s  %-14s\n', 'k(cyc/m)', 'k(rad/m)', '能量占比(%)');
    for ii = 1:n_keep_x
        fprintf('%-12.6f  %-14.6f  %-14.6f\n', dominant_k_cyc(ii), dominant_k_rad(ii), 100*dominant_energy_frac_x(ii));
    end
    fprintf('累计能量(%%): %.6f\n', 100*cum_x(n_keep_x));
end

function [P_pos, f_axis] = one_sided_energy(P_two_sided, N, Fs)

    P_two_sided = P_two_sided(:).';   
    if mod(N,2)==0
        Npos = N/2 + 1;              
        mult_idx = 2:Npos-1;         
    else
        Npos = (N+1)/2;             
        mult_idx = 2:Npos;           
    end
    P_pos = P_two_sided(1:Npos);
    if ~isempty(mult_idx)
        P_pos(mult_idx) = 2*P_pos(mult_idx);
    end
    df = Fs / N;
    f_axis = (0:Npos-1) * df;         
end


function [c,f,s] = pdefun(x,t,u,dudx) 
    c = [1; 1];
    f = [0.001*dudx(1); 0.004*dudx(2)] ;
    s = [u(1) - u(2) - u(1)^3; 0.4 *u(1) - 0.2*u(2)];
end

function u0 = pdeic(x)

    u0 = [0.8 + 1.0*sin(2*pi*x); -0.4 - 1.0*cos(2*pi*x)];
end

function [pl,ql,pr,qr] = pdebc(xl,ul,xr,ur,t)
    pl = [0; 0];
    ql = [1; 1];
    pr = [0; 0];
    qr = [1; 1];
end
