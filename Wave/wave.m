clc;
close all;
clear all;

c = 20;              
damping =2;        
L = 1;               
T = 1;             
h = 0.01;         
k = h / c; 

Nx = round(L/h) + 1;  
Nt = round(T/k) + 1;  
x = linspace(0, L, Nx);
t = linspace(0, T, Nt);

u = zeros(Nx, Nt);

u(:, 1) = sin(3*pi*x) + sin(5*pi*x);

u(1, :)   = 0;    
u(end, :) = 0;    

r = (c*k/h)^2;
d = damping*k/2; 

for i = 2:Nx-1
    u(i, 2) = (1 - r)*u(i, 1) + ...
        (r/2)*(u(i+1, 1) + u(i-1, 1));
end

for j = 2:Nt-1
    for i = 2:Nx-1

        u(i, j+1) = (2*(1 - r)*u(i, j) + ...
                     r*(u(i+1, j) + u(i-1, j)) - ...
                     (1 - d)*u(i, j-1)) / (1 + d);
                    
                     
    end
end

step_x = 10;     
step_t = 10;    

u_small = u(1:step_x:end, 1:step_t:end);  
x_small = x(1:step_x:end);
t_small = t(1:step_t:end);

[X_grid, T_grid] = meshgrid(x_small, t_small); 
X_star = [T_grid(:), X_grid(:)];
u_star = u_small';          
U_star = u_star(:);

noise_level = 0.05;
u_std = std(u_small(:));             
u_small = u_small + noise_level * u_std * randn(size(u_small));

energy_threshold = 0.98;  

Nt_s = numel(t_small);
Nx_s = numel(x_small);
dt   = t_small(2) - t_small(1);
dx   = x_small(2) - x_small(1);
Fs_t = 1/dt;             
Fs_x = 1/dx;           

df_t = Fs_t / Nt_s;
dk_x = Fs_x / Nx_s;

Ut_full = fft(u_small, [], 2);           
Pt_full = abs(Ut_full).^2;                
Pt_sum  = sum(Pt_full, 1);                

if mod(Nt_s,2)==0

    Npos_t = Nt_s/2 + 1;
else

    Npos_t = (Nt_s+1)/2;
end
Pt_pos = Pt_sum(1:Npos_t);

pos_idx = 2:Npos_t-1;                       
if ~isempty(pos_idx)
    Pt_pos(pos_idx) = 2*Pt_pos(pos_idx);
end

f_axis = (0:Npos_t-1) * df_t;

[Pt_sorted, idx_sorted_t] = sort(Pt_pos, 'descend');
cum_energy_t = cumsum(Pt_sorted) / sum(Pt_pos);
n_keep_t = find(cum_energy_t >= energy_threshold, 1, 'first');
keep_idx_t = idx_sorted_t(1:n_keep_t);

dominant_freqs = f_axis(keep_idx_t);
dominant_energy_frac_t = Pt_sorted(1:n_keep_t) / sum(Pt_pos);

Ux_full = fft(u_small, [], 1);             
Px_full = abs(Ux_full).^2;                  
Px_sum  = sum(Px_full, 2);                 
Px_sum  = Px_sum(:).';                     

if mod(Nx_s,2)==0
    Npos_x = Nx_s/2 + 1;
else
    Npos_x = (Nx_s+1)/2;
end
Px_pos = Px_sum(1:Npos_x);

pos_idx_x = 2:Npos_x-1;
if ~isempty(pos_idx_x)
    Px_pos(pos_idx_x) = 2*Px_pos(pos_idx_x);
end

kx_cyc = (0:Npos_x-1) * dk_x;         
kx_rad = 2*pi*kx_cyc;                 

[Px_sorted, idx_sorted_x] = sort(Px_pos, 'descend');
cum_energy_x = cumsum(Px_sorted) / sum(Px_pos);
n_keep_x = find(cum_energy_x >= energy_threshold, 1, 'first');
keep_idx_x = idx_sorted_x(1:n_keep_x);

dominant_k_cyc = kx_cyc(keep_idx_x);
dominant_k_rad = kx_rad(keep_idx_x);
dominant_energy_frac_x = Px_sorted(1:n_keep_x) / sum(Px_pos);

fprintf('================= 时空分离 FFT 分析结果 =================\n');
fprintf('降采样后尺寸: Nx_small = %d, Nt_small = %d\n', Nx_s, Nt_s);
fprintf('时间采样: dt = %.6f s, Fs_t = %.6f Hz, df_t = %.6f Hz\n', dt, Fs_t, df_t);
fprintf('空间采样: dx = %.6f m, Fs_x = %.6f cyc/m, dk_x = %.6f cyc/m\n', dx, Fs_x, dk_x);
fprintf('能量阈值: %.2f%%\n\n', energy_threshold*100);

fprintf('—— 时间方向（沿 t）主频分量（覆盖 ≥ %.2f%% 能量）——\n', energy_threshold*100);
fprintf('总主分量数: %d\n', n_keep_t);
fprintf('%-12s  %-12s\n', '频率(Hz)', '能量占比(%)');
for ii = 1:n_keep_t
    fprintf('%-12.6f  %-12.6f\n', dominant_freqs(ii), 100*dominant_energy_frac_t(ii));
end
fprintf('累计能量(%%): %.6f\n\n', 100*cum_energy_t(n_keep_t));

fprintf('—— 空间方向（沿 x）主波数分量（覆盖 ≥ %.2f%% 能量）——\n', energy_threshold*100);
fprintf('总主分量数: %d\n', n_keep_x);
fprintf('%-12s  %-14s  %-12s\n', 'k(cyc/m)', 'k(rad/m)', '能量占比(%)');
for ii = 1:n_keep_x
    fprintf('%-12.6f  %-14.6f  %-12.6f\n', dominant_k_cyc(ii), dominant_k_rad(ii), 100*dominant_energy_frac_x(ii));
end
fprintf('累计能量(%%): %.6f\n', 100*cum_energy_x(n_keep_x));
fprintf('=========================================================\n');