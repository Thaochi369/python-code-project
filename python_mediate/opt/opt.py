import pandas as pd
import numpy as np
import random
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
from matplotlib.ticker import FuncFormatter
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr 

# 0. CẤU HÌNH & HẠT GIỐNG
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_FOLDER = 'data'
INPUT_FILE = os.path.join(DATA_FOLDER, 'laptop_processed.csv')
OUTPUT_FOLDER = 'results'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 1. CLASS CÁ THỂ
class Individual:
    def __init__(self, solution_vector):
        self.solution = np.array(solution_vector, dtype=int)
        self.fitness = []
        self.rank = 0
        self.crowding_dist = 0
        self.domination_count = 0
        self.dominated_solutions = []

# 2. BỘ TỐI ƯU NSGA-II
class NSGA2_Optimizer:
    def __init__(self, df_items, n_items=1, budget=1e9, max_unique_models=None):
        self.df = df_items
        self.n_items = n_items
        self.budget = budget
        self.max_unique_models = max_unique_models if max_unique_models else n_items
        
        self.perfs = df_items['Performance_Score'].values
        self.prices = df_items['Price_VND'].values
        self.energies = df_items['TDP'].values
        self.num_products = len(df_items)

    def calculate_objectives(self, individual):
        counts = individual.solution
        
        # Giá trị thô
        raw_perf = -np.sum(counts * self.perfs) 
        raw_price = np.sum(counts * self.prices)
        raw_energy = np.sum(counts * self.energies)
        
        f1, f2, f3 = raw_perf, raw_price, raw_energy
        
        # Phạt nếu vượt ngân sách
        if raw_price > self.budget:
            violation = raw_price - self.budget
            penalty_ratio = violation / self.budget
            
            # 1. Phạt giá
            f2 = self.budget + violation * 10
            
            # 2. Phạt hiệu năng
            penalty_perf = abs(raw_perf) * penalty_ratio
            f1 = raw_perf + penalty_perf
            
            # 3. Phạt năng lượng
            f3 = raw_energy * (1.0 + penalty_ratio)
            
        individual.fitness = [f1, f2, f3]
        return individual

    def fast_non_dominated_sort(self, population):
        fronts = [[]]
        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []
            for q in population:
                p_dom_q = all(np.array(p.fitness) <= np.array(q.fitness)) and \
                          any(np.array(p.fitness) < np.array(q.fitness))
                q_dom_p = all(np.array(q.fitness) <= np.array(p.fitness)) and \
                          any(np.array(q.fitness) < np.array(p.fitness))
                
                if p_dom_q:
                    p.dominated_solutions.append(q)
                elif q_dom_p:
                    p.domination_count += 1
            
            if p.domination_count == 0:
                p.rank = 1
                fronts[0].append(p)
        
        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 2
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
        return fronts[:-1]

    def calculate_crowding_distance(self, front):
        l = len(front)
        if l == 0:
            return
        
        if l <= 2:
            for ind in front:
                ind.crowding_dist = float('inf')
            return

        for ind in front:
            ind.crowding_dist = 0
            
        num_obj = len(front[0].fitness)
        for m in range(num_obj):
            front.sort(key=lambda x: x.fitness[m])
            front[0].crowding_dist = float('inf')
            front[-1].crowding_dist = float('inf')
            
            m_range = front[-1].fitness[m] - front[0].fitness[m]
            if m_range == 0:
                m_range = 1e-6
            
            for i in range(1, l-1):
                front[i].crowding_dist += (front[i+1].fitness[m] - front[i-1].fitness[m]) / m_range

    def tournament_selection(self, population):
        offspring = []
        for _ in range(len(population)):
            i1, i2 = random.sample(range(len(population)), 2)
            p1, p2 = population[i1], population[i2]
            
            if p1.rank < p2.rank:
                winner = p1
            elif p1.rank > p2.rank:
                winner = p2
            elif p1.crowding_dist > p2.crowding_dist:
                winner = p1
            else:
                winner = p2
            offspring.append(winner)
        return offspring

    def repair_solution(self, sol):
        # 1. Gom nhóm
        indices = np.where(sol > 0)[0]
        if len(indices) > self.max_unique_models:
            top_indices = sorted(indices, key=lambda i: sol[i], reverse=True)[:self.max_unique_models]
            new_sol = np.zeros_like(sol)
            for i in top_indices:
                new_sol[i] = sol[i]
            sol = new_sol

        # 2. Sửa tổng số lượng
        current_sum = np.sum(sol)
        
        # Thừa -> Bớt
        while current_sum > self.n_items:
            indices = np.where(sol > 0)[0]
            if len(indices) > 0:
                idx = random.choice(indices)
                sol[idx] -= 1
                current_sum -= 1
            else:
                break
            
        # Thiếu -> Thêm
        while current_sum < self.n_items:
            indices = np.where(sol > 0)[0]
            if len(indices) > 0:
                idx = random.choice(indices)
            else:
                top_models = np.argsort(self.perfs)[-self.max_unique_models:]
                idx = random.choice(top_models)
            
            sol[idx] += 1
            current_sum += 1
            
        return sol

    def create_offspring(self, parent1, parent2, mutation_rate=0.1):
        cut = random.randint(1, self.num_products - 2)
        child_sol = np.concatenate((parent1.solution[:cut], parent2.solution[cut:]))
        
        if random.random() < mutation_rate:
            idx1, idx2 = random.sample(range(self.num_products), 2)
            child_sol[idx1], child_sol[idx2] = child_sol[idx2], child_sol[idx1]

        child_sol = self.repair_solution(child_sol)
        return Individual(child_sol)

    def run(self, pop_size=200, generations=100):
        print(f"Bắt đầu tối ưu (N={self.n_items}, Budget={self.budget:,.0f})")
        
        population = []
        for _ in range(pop_size):
            sol = np.zeros(self.num_products, dtype=int)
            if self.max_unique_models < self.num_products:
                selected_models = np.random.choice(self.num_products, self.max_unique_models, replace=False)
                for _ in range(self.n_items):
                    sol[random.choice(selected_models)] += 1
            else:
                for _ in range(self.n_items):
                    sol[random.randint(0, self.num_products-1)] += 1
            
            population.append(self.calculate_objectives(Individual(sol)))

        history = []
        for gen in range(generations):
            parents = self.tournament_selection(population)
            offspring = []
            for i in range(0, pop_size, 2):
                if i+1 < pop_size:
                    c1 = self.create_offspring(parents[i], parents[i+1])
                    c2 = self.create_offspring(parents[i+1], parents[i])
                    offspring.extend([self.calculate_objectives(c1), self.calculate_objectives(c2)])
            
            combined = population + offspring
            fronts = self.fast_non_dominated_sort(combined)
            new_pop = []
            for front in fronts:
                self.calculate_crowding_distance(front)
                if len(new_pop) + len(front) <= pop_size:
                    new_pop.extend(front)
                else:
                    front.sort(key=lambda x: x.crowding_dist, reverse=True)
                    new_pop.extend(front[:pop_size - len(new_pop)])
                    break
            population = new_pop
            
            valid_pop = [ind for ind in population if ind.fitness[1] <= self.budget]
            if valid_pop:
                best_perf = -min([ind.fitness[0] for ind in valid_pop])
                history.append(best_perf)
            else:
                history.append(0)

            if (gen+1) % 10 == 0:
                print(f"   Gen {gen+1}/{generations} done.")

        return self.fast_non_dominated_sort(population)[0], history

# 3. PHÂN TÍCH & XUẤT KẾT QUẢ
class ResultAnalyzer:
    def __init__(self, optimizer, pareto_front, label):
        self.opt = optimizer
        self.front = pareto_front
        self.label = label
        
        data = []
        for ind in self.front:
            indices = np.where(ind.solution > 0)[0]
            desc_list = []
            for i in indices:
                qty = ind.solution[i]
                row = self.opt.df.iloc[i]
                name = row['Model']
                price = row['Price_VND']
                ram = row['Ram']
                ssd = row['SSD']
                g3d = row['G3Dmark']
                tdp = row['TDP']
                
                detail_str = (f"{qty}x {name}<br>"
                              f"&nbsp;&nbsp;[Gia: {price:,.0f} | RAM: {ram}GB | "
                              f"SSD: {ssd}GB | G3D: {g3d} | TDP: {tdp}W]")
                desc_list.append(detail_str)
            
            res_dict = {
                'Total_Perf': -ind.fitness[0],
                'Total_Price': ind.fitness[1],
                'Total_Energy': ind.fitness[2],
                'Solution_Vector': ind.solution,
                'Details_Tooltip': "<br>".join(desc_list),
                'Num_Models': len(indices) 
            }
            data.append(res_dict)
            
        self.df_res = pd.DataFrame(data)

    def identify_scenarios(self):
        if self.df_res.empty:
            return None
        
        s_budget = self.df_res.loc[self.df_res['Total_Price'].idxmin()]
        s_perf = self.df_res.loc[self.df_res['Total_Perf'].idxmax()]
        
        p_min, p_max = self.df_res['Total_Price'].min(), self.df_res['Total_Price'].max()
        perf_min, perf_max = self.df_res['Total_Perf'].min(), self.df_res['Total_Perf'].max()
        
        norm_price = (self.df_res['Total_Price'] - p_min) / (p_max - p_min + 1e-6)
        norm_perf = (self.df_res['Total_Perf'] - perf_min) / (perf_max - perf_min + 1e-6)
        
        dist = np.sqrt(norm_price**2 + (1-norm_perf)**2)
        s_balanced = self.df_res.loc[dist.idxmin()]
        
        return {'Budget': s_budget, 'Performance': s_perf, 'Balanced': s_balanced}

    def export_csv(self):
        filename = os.path.join(OUTPUT_FOLDER, f'pareto_front_{self.label}.csv')
        export_df = self.df_res.drop(columns=['Solution_Vector', 'Details_Tooltip'])
        export_df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f" Đã xuất CSV: {filename}")

    def plot_static_chart_3d(self, scenarios):
        plt.style.use('seaborn-v0_8-whitegrid')
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.scatter(self.df_res['Total_Price'], self.df_res['Total_Perf'], self.df_res['Total_Energy'],
                   c='lightgray', alpha=0.6, s=60, marker='o', 
                   label='Pareto Front', edgecolors='darkgray', linewidths=0.5)
        
        colors = {'Budget': 'green', 'Performance': 'red', 'Balanced': 'blue'}
        markers = {'Budget': 'v', 'Performance': '^', 'Balanced': '*'}
        
        for name, row in scenarios.items():
            price_val = row['Total_Price']
            if price_val >= 1e9:
                price_str = f"{price_val/1e9:.1f}B"
            else:
                price_str = f"{price_val/1e6:.0f}M"

            ax.scatter(row['Total_Price'], row['Total_Perf'], row['Total_Energy'],
                       c=colors[name], s=300, marker=markers[name],
                       label=f'{name} ({price_str})', 
                       edgecolors='black', linewidths=1.5, alpha=0.9)

        def currency_formatter(x, pos):
            if x >= 1e9:
                return f'{x*1e-9:.1f}B'
            return f'{x*1e-6:.0f}M'
        
        ax.xaxis.set_major_formatter(FuncFormatter(currency_formatter))

        ax.set_xlabel('Tổng Giá (VNĐ)', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_ylabel('Tổng Hiệu Năng', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_zlabel('Tổng Năng Lượng (W)', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_title(f'Không gian Đa mục tiêu 3D ({self.label})', fontsize=13, fontweight='bold')
        
        ax.view_init(elev=25, azim=135)
        ax.legend(fontsize=10, loc='upper left', frameon=True, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(OUTPUT_FOLDER, f'3d_chart_{self.label}.png')
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f" Đã xuất biểu đồ tĩnh 3D: {filename}")

    def plot_dynamic_chart_3d(self, scenarios):
        self.df_res['Scenario_Type'] = 'Pareto Solution'
        for name, row in scenarios.items():
            self.df_res.loc[row.name, 'Scenario_Type'] = name

        fig = px.scatter_3d(
            self.df_res, x='Total_Price', y='Total_Perf', z='Total_Energy', 
            color='Scenario_Type',
            hover_data={'Details_Tooltip': True, 'Total_Price': ':,.0f', 
                        'Total_Perf': ':.2f', 'Total_Energy': ':.2f', 'Scenario_Type': False, 'Solution_Vector': False},
            title=f"Biểu đồ 3D ({self.label})",
            color_discrete_map={'Pareto Solution': 'gray', 'Budget': 'green', 
                                'Performance': 'red', 'Balanced': 'blue'}
        )
        fig.update_scenes(xaxis_autorange="reversed", zaxis_autorange="reversed")
        fig.update_traces(hovertemplate="<b>%{data.name}</b><br>Giá: %{x:,.0f}<br>Perf: %{y:.2f}<br>Energy: %{z:.2f}<br><b>%{customdata[0]}</b><extra></extra>")
        
        fig.write_html(os.path.join(OUTPUT_FOLDER, f'3d_interactive_{self.label}.html'))
        print(f" Đã xuất biểu đồ động: 3d_interactive_{self.label}.html")
    
    def plot_convergence(self, history):
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(history)), history, marker='o', linestyle='-', color='b', linewidth=2)
        plt.title(f'Biểu đồ Hội tụ ({self.label})', fontsize=14, fontweight='bold')
        plt.xlabel('Thế hệ (Generation)', fontsize=11)
        plt.ylabel('Hiệu năng Tốt nhất', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(OUTPUT_FOLDER, f'convergence_{self.label}.png')
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f" Đã xuất biểu đồ hội tụ: {filename}")

    
    # PHÂN TÍCH ĐÁNH ĐỔI (TRADE-OFF) 
    def plot_tradeoff_analysis(self):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Price vs Perf
        ax1 = axes[0]
        ax1.scatter(self.df_res['Total_Price'], self.df_res['Total_Perf'], alpha=0.6, c='steelblue', edgecolors='black')
        
        # Kiểm tra len > 1 để tránh crash và tính Pearson R
        if len(self.df_res) > 1:
            z = np.polyfit(self.df_res['Total_Price'], self.df_res['Total_Perf'], 1)
            p = np.poly1d(z)
            # Tính Pearson R
            corr, _ = pearsonr(self.df_res['Total_Price'], self.df_res['Total_Perf'])
            ax1.plot(self.df_res['Total_Price'], p(self.df_res['Total_Price']), "r--", label=f'Xu hướng (r={corr:.3f})')
            ax1.legend()
            
        ax1.set_xlabel('Tổng Giá (VNĐ)')
        ax1.set_ylabel('Tổng Hiệu Năng')
        ax1.set_title('Tương quan Giá - Hiệu năng')
        ax1.grid(True, alpha=0.3)
        
        # 2. Perf vs Energy
        ax2 = axes[1]
        ax2.scatter(self.df_res['Total_Perf'], self.df_res['Total_Energy'], alpha=0.6, c='coral', edgecolors='black')
        
        # Kiểm tra len > 1
        if len(self.df_res) > 1:
            z2 = np.polyfit(self.df_res['Total_Perf'], self.df_res['Total_Energy'], 1)
            p2 = np.poly1d(z2)
            corr2, _ = pearsonr(self.df_res['Total_Perf'], self.df_res['Total_Energy'])
            ax2.plot(self.df_res['Total_Perf'], p2(self.df_res['Total_Perf']), "g--", label=f'Xu hướng (r={corr2:.3f})')
            ax2.legend()
            
        ax2.set_xlabel('Tổng Hiệu Năng')
        ax2.set_ylabel('Tổng Năng Lượng (W)')
        ax2.set_title('Tương quan Hiệu năng - Năng lượng')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = os.path.join(OUTPUT_FOLDER, f'tradeoff_analysis_{self.label}.png')
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f" Đã xuất phân tích đánh đổi: {filename}")

        # In kết quả tương quan ra console để tiện biện luận
        if len(self.df_res) > 1:
            print(f"\n  TƯƠNG QUAN ({self.label}):")
            print(f"   - Giá - Hiệu năng: r = {corr:.3f}")
            print(f"   - Hiệu năng - Năng lượng: r = {corr2:.3f}")

    def compare_traditional(self, budget, n_items):
        avg_budget = budget / n_items
        candidates = self.opt.df[self.opt.df['Price_VND'] <= avg_budget]
        
        if candidates.empty:
            print("   [So sánh] Không tìm thấy máy phù hợp cho phương pháp truyền thống.")
            return

        best_trad_idx = candidates['Performance_Score'].idxmax()
        best_traditional = candidates.loc[best_trad_idx]
        
        trad_perf = best_traditional['Performance_Score'] * n_items
        trad_price = best_traditional['Price_VND'] * n_items
        trad_energy = best_traditional['TDP'] * n_items
        
        scenarios = self.identify_scenarios()
        nsga2_res = scenarios['Performance']
        
        nsga2_perf = nsga2_res['Total_Perf']
        nsga2_price = nsga2_res['Total_Price']
        nsga2_energy = nsga2_res['Total_Energy']
        
        diff_perf = ((nsga2_perf - trad_perf) / trad_perf) * 100
        diff_price = ((trad_price - nsga2_price) / trad_price) * 100
        diff_energy = ((trad_energy - nsga2_energy) / trad_energy) * 100
        
        print(f"\n   SO SÁNH ĐA CHIỀU (N={n_items}):")
        print(f"   1. HIỆU NĂNG: {diff_perf:+.2f}% (NSGA-II vs Trad)")
        print(f"   2. GIÁ TIỀN:  {diff_price:+.2f}% (Dương là Rẻ hơn)")
        print(f"   3. ĐIỆN NĂNG: {diff_energy:+.2f}% (Dương là Tiết kiệm hơn)")
        
        if diff_perf < 0 and (diff_price > 0 or diff_energy > 0):
            print("   => NHẬN XÉT: NSGA-II chấp nhận giảm nhẹ Hiệu năng để tối ưu hóa Giá/Điện.")
        elif diff_perf >= 0:
            print("   => NHẬN XÉT: NSGA-II tìm ra cấu hình vượt trội hoặc ngang bằng.")

# PHÂN TÍCH ẢNH HƯỞNG NGÂN SÁCH 
def analyze_budget_impact(df, n_items, budgets):
    print(f" PHÂN TÍCH ĐỘ NHẠY NGÂN SÁCH (N={n_items})")
    
    results = []
    for budget in budgets:
        print(f"   Testing Budget: {budget/1e9:.2f}B...")
        opt = NSGA2_Optimizer(df, n_items=n_items, budget=budget, max_unique_models=3)
        
        front, _ = opt.run(pop_size=200, generations=100) 
        
        if len(front) > 0:
            max_perf = -min([ind.fitness[0] for ind in front])
            results.append({'Budget': budget, 'Max_Perf': max_perf})
    
    if results:
        df_res = pd.DataFrame(results)
        plt.figure(figsize=(8, 5))
        plt.plot(df_res['Budget']/1e9, df_res['Max_Perf'], marker='o', linewidth=2, color='purple')
        plt.title(f'Độ nhạy: Hiệu năng theo Ngân sách (N={n_items})')
        plt.xlabel('Ngân sách (Tỷ VNĐ)')
        plt.ylabel('Max Hiệu năng')
        plt.grid(True, linestyle='--')
        
        filename = os.path.join(OUTPUT_FOLDER, f'budget_sensitivity_N{n_items}.png')
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f" Đã xuất biểu đồ độ nhạy: {filename}")

# 4. HÀM MAIN
def main():
    if not os.path.exists(INPUT_FILE):
        print(f" Lỗi: Không tìm thấy {INPUT_FILE}")
        return
    
    df = pd.read_csv(INPUT_FILE)
    print(f" Đã đọc {len(df)} dòng dữ liệu.")
    
    configs = [
        {'n': 1,  'budget': 50_000_000,    'label': 'N1_Personal',   'max_models': 1},
        {'n': 20, 'budget': 1_000_000_000, 'label': 'N20_SmallTeam', 'max_models': 3}
    ]
    
    for cfg in configs:
        print(f" {cfg['label']}: N={cfg['n']}, Budget={cfg['budget']:,.0f}")
        
        opt = NSGA2_Optimizer(df, n_items=cfg['n'], budget=cfg['budget'], 
                              max_unique_models=cfg['max_models'])
        
        front, history = opt.run(pop_size=200, generations=100)
        
        analyzer = ResultAnalyzer(opt, front, label=cfg['label'])
        scenarios = analyzer.identify_scenarios()
        
        if scenarios:
            analyzer.export_csv()
            analyzer.plot_static_chart_3d(scenarios)
            analyzer.plot_dynamic_chart_3d(scenarios)
            
            # Gọi các hàm phân tích
            analyzer.plot_convergence(history)
            analyzer.plot_tradeoff_analysis() 
            analyzer.compare_traditional(cfg['budget'], cfg['n'])
            
            print(f"\n   >>> KẾT QUẢ SƠ BỘ:")
            for s_name, s_row in scenarios.items():
                print(f"   * {s_name}: {s_row['Total_Price']:,.0f} VNĐ | Perf={s_row['Total_Perf']:.2f}")
        else:
            print(" Không tìm thấy giải pháp!")

    # Chạy phân tích độ nhạy (chỉ N=20)
    analyze_budget_impact(df, n_items=20, budgets=[1e9, 1.5e9, 2e9, 2.5e9])

    print(f"\n DONE! Folder: '{OUTPUT_FOLDER}/'")

if __name__ == "__main__":
    main()