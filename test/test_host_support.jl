# test_host_support.jl — which hosts RepliBuild claims, and that the claim, CI
# and the manual say the same thing.
#
# Since 2026-12-19 Linux x86-64 is the one host every change is run on.
# Windows x86-64 and Linux AArch64 are paused: their code is in the package and
# loads, nothing runs there, and loading says so. Everything else is refused,
# as before. `RepliBuild.host_support` is the one verdict.
#
# A claim that nothing measures is what this change removed, so the three
# places that state it are held equal here: the verdict, the hosts CI's
# toolchain-free suite runs on (.github/workflows/test.yml), and the platform
# table of the manual (docs/src/support.md). Bringing a host back, or pausing
# another, moves all three in one change or this file is red.
#
# No toolchain; every host is asked about from this one, through the
# function's arguments.

using Test
using RepliBuild

const _HS_ROOT = dirname(@__DIR__)

# The hosts a verdict is stated for by name, with the label of each one's row
# in the manual's table.
const _HS_NAMED = (
    ((:Linux, :x86_64), "Linux, x86-64"),
    ((:Linux, :aarch64), "Linux, AArch64"),
    ((:NT, :x86_64), "Windows, x86-64"),
)

@testset "host_support: one verdict per host" begin
    hs = RepliBuild.host_support

    @test hs(:Linux, :x86_64) == (:supported, "")

    paused = ((:NT, :x86_64, "Windows", RepliBuild.WINDOWS_LAST_RUN),
              (:Windows, :x86_64, "Windows", RepliBuild.WINDOWS_LAST_RUN),
              (:Linux, :aarch64, "Linux AArch64", RepliBuild.AARCH64_LAST_RUN))
    for (kernel, arch, name, last_run) in paused
        status, message = hs(kernel, arch)
        @test (kernel, arch, status) == (kernel, arch, :paused)
        # It names the host, when it last ran there, and what is tested instead.
        @test occursin("not tested on $name", message)
        @test occursin(last_run, message)
        @test occursin("Linux x86-64", message)
    end

    refused = ((:Darwin, :aarch64), (:Darwin, :x86_64), (:Apple, :aarch64),
               (:NT, :aarch64), (:Linux, :riscv64), (:Linux, :i686),
               (:FreeBSD, :x86_64))
    for (kernel, arch) in refused
        status, message = hs(kernel, arch)
        @test (kernel, arch, status) == (kernel, arch, :unsupported)
        @test occursin("detected $kernel on $arch", message)
    end
    # macOS is refused for its own reason, and only macOS is told so.
    @test occursin("macOS is unsupported", last(hs(:Darwin, :aarch64)))
    @test !occursin("macOS is unsupported", last(hs(:Linux, :riscv64)))

    # The default is this host's, and a host that loaded the package is not one
    # the gate refuses.
    @test hs() == hs(Sys.KERNEL, Sys.ARCH)
    @test first(hs()) !== :unsupported
end

@testset "loading: refuse, warn once, or say nothing" begin
    hs = RepliBuild.host_support
    gate = RepliBuild._host_gate

    @test_throws ErrorException gate(hs(:Darwin, :aarch64)...)
    @test_throws ErrorException gate(hs(:Linux, :riscv64)...; generating_output = true)

    for host in ((:NT, :x86_64), (:Linux, :aarch64))
        @test_logs (:warn, r"not tested on") gate(hs(host...)...; generating_output = false)
        # Not again in a precompile worker.
        @test_logs gate(hs(host...)...; generating_output = true)
    end

    @test_logs gate(hs(:Linux, :x86_64)...; generating_output = false)
    @test gate(hs(:Linux, :x86_64)...) === nothing
end

# A GitHub runner label to the host it is.
function _hs_runner_host(label::AbstractString)
    arch = endswith(label, "-arm") ? :aarch64 : :x86_64
    startswith(label, "ubuntu-") && return (:Linux, arch)
    startswith(label, "windows-") && return (:NT, arch)
    startswith(label, "macos-") && return (:Darwin, :aarch64)
    return nothing
end

@testset "CI runs the supported hosts, and only those" begin
    hs = RepliBuild.host_support
    workflow = read(joinpath(_HS_ROOT, ".github", "workflows", "test.yml"), String)
    m = match(r"^\s*os:\s*\[([^\]]*)\]\s*$"m, workflow)
    @test m !== nothing
    runners = m === nothing ? String[] : String.(strip.(split(m.captures[1], ',')))
    @test !isempty(runners)

    hosts = map(_hs_runner_host, runners)
    for (runner, host) in zip(runners, hosts)
        # A label this file cannot place is a failure, not a pass.
        @test (runner, host !== nothing) == (runner, true)
        host === nothing && continue
        @test (runner, first(hs(host...))) == (runner, :supported)
    end
    for (host, _) in _HS_NAMED
        first(hs(host...)) === :supported || continue
        @test (host, host in hosts) == (host, true)
    end
    # The loops above ran over something.
    @test count(((host, _),) -> first(hs(host...)) === :supported, _HS_NAMED) >= 1
end

@testset "the manual's platform table says what the verdict says" begin
    hs = RepliBuild.host_support
    word = Dict(:supported => "Supported", :paused => "Paused")
    rows = filter(l -> startswith(l, "|"), readlines(joinpath(_HS_ROOT, "docs", "src", "support.md")))
    checked = 0
    for (host, label) in _HS_NAMED
        row = filter(l -> startswith(l, "| " * label), rows)
        @test (label, length(row)) == (label, 1)
        length(row) == 1 || continue
        cells = strip.(split(only(row), '|'; keepempty = false))
        @test (label, startswith(cells[2], word[first(hs(host...))])) == (label, true)
        checked += 1
    end
    @test checked == length(_HS_NAMED)
    # macOS is in the table as refused.
    mac = filter(l -> startswith(l, "| macOS"), rows)
    @test length(mac) == 1 && occursin("Not supported", only(mac))
end
