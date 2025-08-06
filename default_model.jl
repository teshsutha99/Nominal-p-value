using Pumas
using PumasUtilities
using Random
using AlgebraOfGraphics
using CairoMakie
using CSV
using DataFramesMeta
using Dates
using LinearAlgebra

####default model##
pk_cov = @model begin
    @param begin
        tvcl ∈ RealDomain(lower = 0)
        tvvc ∈ RealDomain(lower = 0)
        θ_cov ∈ RealDomain(lower = 0)
        Ω ∈ PDiagDomain(2) 
        σ ∈ RealDomain(lower = 0)
    end
    
    @random begin
        η ~ MvNormal(Ω)  # η = [η_cl, η_v]
    end
    @covariates cov
    @pre begin
        # Lognormal IIV: Pi = P̃ * exp(ηPi)
        Cl = tvcl * (1 + θ_cov * cov) * exp(η[1])  # η[1] is η_cl
        Vc = tvvc * exp(η[2])  # η[2] is η_v
    end
    
    @dynamics begin
        Central' = -(Cl / Vc) * Central
    end
    
    @derived begin
        cp := @.Central / Vc
        dv ~ @.Normal(cp, cp*exp(σ))
    end
end

# Define parameters matching the simulation description
param_cov = (
    tvcl = 10.0,    # 10 L/hr
    tvvc = 100.0,   # 100 L 
    Ω = Diagonal([0.09, 0.09]),
    θ_cov = 0.2,  
    σ = 0.1
)

param_true = (
    tvcl = 10.0,    # 10 L/hr
    tvvc = 100.0,   # 100 L 
    Ω = Diagonal([0.009, 0.009]),
    θ_cov = 0,  
    σ = 0.1
)

# Create population (50 individuals) with fixed seed for reproducibility
Random.seed!(123)
pop_true = [
    Subject(id = i,
           events = DosageRegimen(1.0, time=0),
           covariates = (; cov = rand() < 0.5 ? 1.0 : 0.0)
    ) 
    for i = 1:50
]

# Simulate the data at specified time points
obstimes = [1.75, 7.0]  # 1.75 and 7 hours after dosing
sim_true = simobs(pk_cov, pop_true, param_true, rng = Random.Xoshiro(123), obstimes=obstimes)
pop_true = Subject.(sim_true)
DataFrame(pop_true)
fit_reduced = fit(pk_cov, pop_true, param_true, FO(), constantcoef = (θ_cov=0,))

fit_full = fit(pk_cov, pop_true, param_cov, FO())

lrt_result = lrtest(fit_reduced, fit_full)


# Your existing model definition
pk_cov = @model begin    
    @param begin        
        tvcl ∈ RealDomain(lower = 0)        
        tvvc ∈ RealDomain(lower = 0)        
        θ_cov ∈ RealDomain(lower = 0)        
        Ω ∈ PDiagDomain(2)         
        σ ∈ RealDomain(lower = 0)    
    end         
    
    @random begin        
        η ~ MvNormal(Ω)  # η = [η_cl, η_v]    
    end    
    
    @covariates cov    
    
    @pre begin        
        # Lognormal IIV: Pi = P̃ * exp(ηPi)        
        Cl = tvcl * (1 + θ_cov * cov) * exp(η[1])  # η[1] is η_cl        
        Vc = tvvc * exp(η[2])  # η[2] is η_v    
    end         
    
    @dynamics begin        
        Central' = -(Cl / Vc) * Central    
    end         
    
    @derived begin        
        cp := @.Central / Vc        
        dv ~ @.Normal(cp, cp*exp(σ))    
    end 
end

# Parameters for simulation (under null hypothesis: θ_cov = 0)
param_true = (    
    tvcl = 10.0,    # 10 L/hr    
    tvvc = 100.0,   # 100 L     
    Ω = Diagonal([0.09, 0.09]),    
    θ_cov = 0.0,    # NULL hypothesis: no covariate effect    
    σ = 0.1 
)

# Parameters for full model fitting (allows covariate effect)
param_init_full = (    
    tvcl = 10.0,    
    tvvc = 100.0,     
    Ω = Diagonal([0.09, 0.09]),    
    θ_cov = 0.1,    # Initial estimate for fitting    
    σ = 0.1 
)

# Observation times
obstimes = [1.75, 7.0]  # 1.75 and 7 hours after dosing

# Function to generate a single dataset
function generate_dataset(seed_val::Int, n_subjects::Int = 50)
    Random.seed!(seed_val)
    
    # Create new population with random covariates
    pop = [
        Subject(
            id = i,
            events = DosageRegimen(1.0, time=0),
            covariates = (; cov = rand() < 0.5 ? 1.0 : 0.0)
        ) 
        for i = 1:n_subjects
    ]
    
    # Simulate observations for this population
    sim_data = simobs(
        pk_cov, 
        pop, 
        param_true, 
        rng = Random.Xoshiro(seed_val), 
        obstimes = obstimes
    )
    
    return Subject.(sim_data)
end

# Function to check if a fit converged 
function check_convergence(fit)
    try
        # Different ways to check convergence in Pumas
        if hasfield(typeof(fit), :optim_result)
            return fit.optim_result.converged
        elseif hasfield(typeof(fit), :converged)
            return fit.converged
        else
            # Try to access optimization info through other fields
            return true  # Assume converged if we can't check
        end
    catch
        return false
    end
end

# Function to fit models and perform LRT on a single dataset
function analyze_dataset(dataset, dataset_id, verbose::Bool = false)
    try
        if verbose
            println("Analyzing dataset $dataset_id...")
        end
        
        # Check if dataset is valid
        if isempty(dataset)
            if verbose println("Dataset $dataset_id is empty!") end
            return create_failed_result()
        end
        
        if verbose
            println("Dataset $dataset_id has $(length(dataset)) subjects")
        end
        
        # Fit reduced model (θ_cov fixed to 0)
        if verbose println("Fitting reduced model...") end
        fit_reduced = fit(
            pk_cov, 
            dataset, 
            param_true, 
            FO(), 
            constantcoef = (θ_cov = 0,)
        )
        
        # Check what fields the fit object actually has (only for first dataset)
        if verbose && dataset_id == 1
            println("Fit object type: $(typeof(fit_reduced))")
            println("Fit object fields: $(fieldnames(typeof(fit_reduced)))")
        end
        
        reduced_converged = check_convergence(fit_reduced)
        if verbose println("Reduced model fitted. Converged: $reduced_converged") end
        
        # Fit full model (θ_cov estimated)
        if verbose println("Fitting full model...") end
        fit_full = fit(
            pk_cov, 
            dataset, 
            param_init_full, 
            FO()
        )
        
        full_converged = check_convergence(fit_full)
        if verbose println("Full model fitted. Converged: $full_converged") end
        
        # Try to get log-likelihood
        loglik_reduced = try
            loglikelihood(fit_reduced)
        catch e
            if verbose println("Could not get loglikelihood for reduced model: $e") end
            NaN
        end
        
        loglik_full = try
            loglikelihood(fit_full)
        catch e
            if verbose println("Could not get loglikelihood for full model: $e") end
            NaN
        end
        
        if verbose println("Reduced LL: $loglik_reduced, Full LL: $loglik_full") end
        
        # Try to get parameter estimates
        theta_cov_est = try
            coef(fit_full).θ_cov
        catch e
            if verbose println("Could not get θ_cov estimate: $e") end
            NaN
        end
        
        # Perform likelihood ratio test
        if verbose println("Performing LRT...") end
        lrt_result = try
            lrtest(fit_reduced, fit_full)
        catch e
            if verbose println("LRT failed: $e") end
            return (
                converged_reduced = reduced_converged,
                converged_full = full_converged,
                loglik_reduced = loglik_reduced,
                loglik_full = loglik_full,
                lrt_statistic = NaN,
                p_value = NaN,
                theta_cov_estimate = theta_cov_est,
                successful = false
            )
        end
        
        # Debug: Check what fields the LRT result actually has
        if verbose && dataset_id <= 2
            println("LRT result type: $(typeof(lrt_result))")
            println("LRT result fields: $(fieldnames(typeof(lrt_result)))")
            println("LRT result: $lrt_result")
        end
        
        # Extract LRT statistics with proper field names
        lrt_statistic = try
            if hasfield(typeof(lrt_result), :LRT)
                lrt_result.LRT
            elseif hasfield(typeof(lrt_result), :lrt)
                lrt_result.lrt
            elseif hasfield(typeof(lrt_result), :statistic)
                lrt_result.statistic
            elseif hasfield(typeof(lrt_result), :test_statistic)
                lrt_result.test_statistic
            else
                # Try to access by property name
                getfield(lrt_result, fieldnames(typeof(lrt_result))[1])
            end
        catch e
            if verbose println("Could not extract LRT statistic: $e") end
            NaN
        end
        
        p_value = try
            if hasfield(typeof(lrt_result), :pvalue)
                lrt_result.pvalue
            elseif hasfield(typeof(lrt_result), :p_value)
                lrt_result.p_value
            elseif hasfield(typeof(lrt_result), :p)
                lrt_result.p
            else
                # Try to access by property name - usually second field
                fields = fieldnames(typeof(lrt_result))
                if length(fields) >= 2
                    getfield(lrt_result, fields[2])
                else
                    NaN
                end
            end
        catch e
            if verbose println("Could not extract p-value: $e") end
            NaN
        end
        
        if verbose
            println("LRT completed for dataset $dataset_id")
            println("LRT statistic: $lrt_statistic, p-value: $p_value")
        end
        
        return (
            converged_reduced = reduced_converged,
            converged_full = full_converged,
            loglik_reduced = loglik_reduced,
            loglik_full = loglik_full,
            lrt_statistic = lrt_statistic,
            p_value = p_value,
            theta_cov_estimate = theta_cov_est,
            successful = true
        )
        
    catch e
        if verbose
            println("Error in dataset $dataset_id analysis: ", e)
            println("Stack trace:")
            for (exc, bt) in Base.catch_stack()
                showerror(stdout, exc, bt)
                println()
            end
        end
        return create_failed_result()
    end
end

# Helper function to create failed result
function create_failed_result()
    return (
        converged_reduced = false,
        converged_full = false,
        loglik_reduced = NaN,
        loglik_full = NaN,
        lrt_statistic = NaN,
        p_value = NaN,
        theta_cov_estimate = NaN,
        successful = false
    )
end

# Main simulation function
function run_simulation_study(n_datasets::Int = 1000)
    println("Starting simulation study with $n_datasets datasets...")
    println("Simulating under NULL hypothesis (θ_cov = 0)")
    
    # Initialize results storage
    results = Vector{NamedTuple}(undef, n_datasets)
    
    # Progress tracking
    start_time = time()
    
    # Run simulations
    for i in 1:n_datasets
        if i % 100 == 0 || i <= 5  # Show progress every 100 datasets, plus first 5 for debugging
            println("\n" * "="^40)
            println("PROCESSING DATASET $i/$n_datasets")
            println("="^40)
        end
        
        # Generate new dataset
        dataset = generate_dataset(i)  # Use iteration number as seed for reproducibility
        
        # Analyze dataset
        results[i] = analyze_dataset(dataset, i, i <= 5)  # Verbose output for first 5 only
        
        # Show progress
        if i % 100 == 0
            elapsed = time() - start_time
            successful_so_far = sum([r.successful for r in results[1:i]])
            println("Dataset $i completed ($(round(elapsed, digits=1))s elapsed)")
            println("Successful analyses so far: $successful_so_far/$i ($(round(successful_so_far/i*100, digits=1))%)")
        end
    end
    
    return results
end

# Test function to debug the first dataset
function test_single_dataset()
    println("Testing single dataset generation and fitting...")
    
    # Generate test dataset  
    test_dataset = generate_dataset(123, 50)
    println("Generated dataset with $(length(test_dataset)) subjects")
    
    # Print first subject info
    if !isempty(test_dataset)
        subj1 = test_dataset[1]
        println("First subject ID: $(subj1.id)")
        println("First subject covariates: $(subj1.covariates)")
        println("First subject events: $(subj1.events)")
        
        # Check observations structure
        if hasfield(typeof(subj1), :observations) && !isnothing(subj1.observations)
            obs = subj1.observations
            println("Observations type: $(typeof(obs))")
            
            if hasfield(typeof(obs), :dv)
                println("DV values: $(obs.dv)")
            elseif isa(obs, NamedTuple) && haskey(obs, :dv)
                println("DV values: $(obs.dv)")
            else
                println("Observations structure: $obs")
            end
        else
            println("No observations field found or observations is nothing")
        end
    end
    
    # Try to fit models
    println("\nTesting model fits...")
    result = analyze_dataset(test_dataset, 999, true)  # verbose=true
    println("Test result: $result")
    
    return test_dataset, result
end

# Run test first
println("="^60)
println("RUNNING SINGLE DATASET TEST FIRST")
println("="^60)

test_dataset, test_result = test_single_dataset()

if !test_result.successful
    println("Test failed! Stopping here to debug.")
    println("Check your model definition and parameter values.")
    error("Single dataset test failed")
end

println("Test successful! Proceeding with full simulation...")



results = run_simulation_study(1000)  # Full 1000 datasets

# Convert results to DataFrame for easier analysis
df_results = DataFrame(results)

println("\n" * "="^60)
println("SIMULATION RESULTS SUMMARY")
println("="^60)

# Overall success rate
success_rate = mean(df_results.successful) * 100
println("Overall success rate: $(round(success_rate, digits=1))%")

# Filter successful runs
successful_results = df_results[df_results.successful, :]
n_successful = nrow(successful_results)
println("Number of successful analyses: $n_successful")

if n_successful > 0
    # Convergence rates
    reduced_conv_rate = mean(successful_results.converged_reduced) * 100
    full_conv_rate = mean(successful_results.converged_full) * 100
    
    println("\nConvergence rates:")
    println("  Reduced model: $(round(reduced_conv_rate, digits=1))%")
    println("  Full model: $(round(full_conv_rate, digits=1))%")
    
    # Filter to converged runs only
    converged_results = successful_results[
        successful_results.converged_reduced .& successful_results.converged_full, :
    ]
    n_converged = nrow(converged_results)
    println("  Both models converged: $n_converged runs")
    
    if n_converged > 0
        println("\n" * "-"^40)
        println("TYPE I ERROR ANALYSIS (Converged runs only)")
        println("-"^40)
        
        # Significance levels
        alpha_levels = [0.01, 0.05, 0.10]
        
        for alpha in alpha_levels
            significant = sum(converged_results.p_value .< alpha)
            empirical_alpha = significant / n_converged
            
            println("α = $alpha:")
            println("  Significant results: $significant/$n_converged")
            println("  Empirical Type I error rate: $(round(empirical_alpha, digits=4))")
            
            # 95% confidence interval for empirical Type I error rate
            ci_lower = empirical_alpha - 1.96 * sqrt(empirical_alpha * (1 - empirical_alpha) / n_converged)
            ci_upper = empirical_alpha + 1.96 * sqrt(empirical_alpha * (1 - empirical_alpha) / n_converged)
            println("  95% CI: [$(round(ci_lower, digits=4)), $(round(ci_upper, digits=4))]")
            println()
        end
        
        # LRT statistics summary
        println("-"^40)
        println("LRT STATISTICS SUMMARY")
        println("-"^40)
        println("Mean LRT statistic: $(round(mean(converged_results.lrt_statistic), digits=4))")
        println("SD LRT statistic: $(round(std(converged_results.lrt_statistic), digits=4))")
        println("Median LRT statistic: $(round(median(converged_results.lrt_statistic), digits=4))")
        
        # Theoretical chi-square(1) quantiles for comparison
        theoretical_quantiles = [0.95, 0.99, 0.999]
        println("\nQuantile comparison with χ²(1):")
        for q in theoretical_quantiles
            empirical_q = quantile(converged_results.lrt_statistic, q)
            theoretical_q = quantile(Chisq(1), q)
            println("  $(round(q*100))th percentile - Empirical: $(round(empirical_q, digits=4)), Theoretical: $(round(theoretical_q, digits=4))")
        end
        
        # Parameter estimates summary
        println("\n" * "-"^40)
        println("PARAMETER ESTIMATES SUMMARY")
        println("-"^40)
        println("θ_cov estimates (should be ~0 under null):")
        println("  Mean: $(round(mean(converged_results.theta_cov_estimate), digits=6))")
        println("  SD: $(round(std(converged_results.theta_cov_estimate), digits=6))")
        println("  Min: $(round(minimum(converged_results.theta_cov_estimate), digits=6))")
        println("  Max: $(round(maximum(converged_results.theta_cov_estimate), digits=6))")
        
    else
        println("No runs with both models converged!")
    end
else
    println("No successful runs!")
end

# Save results
println("\n" * "="^60)
println("Saving results to CSV...")
CSV.write("lrt_simulation_results.csv", df_results)
println("Results saved to 'lrt_simulation_results.csv'")

println("\nSimulation study completed!")
println("="^60)